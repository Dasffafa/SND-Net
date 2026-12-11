import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.Input;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3Application;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3ApplicationConfiguration;
import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.graphics.GL20;
import com.badlogic.gdx.graphics.g2d.Batch;
import com.badlogic.gdx.graphics.glutils.ShapeRenderer;
import com.badlogic.gdx.math.Vector2;
import com.badlogic.gdx.scenes.scene2d.Actor;
import com.badlogic.gdx.scenes.scene2d.InputEvent;
import com.badlogic.gdx.scenes.scene2d.InputListener;
import com.badlogic.gdx.scenes.scene2d.Touchable;
import com.badlogic.gdx.utils.JsonReader;
import com.badlogic.gdx.utils.JsonValue;
import com.tann.dice.Main;
import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.die.Die;
import com.tann.dice.gameplay.effect.targetable.Targetable;
import com.tann.dice.gameplay.effect.targetable.ability.Ability;
import com.tann.dice.gameplay.effect.targetable.ability.spell.SpellUtils;
import com.tann.dice.gameplay.effect.targetable.ability.ui.AbilityActor;
import com.tann.dice.gameplay.effect.targetable.ability.ui.AbilityHolder;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.FightLog;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.phase.Phase;
import com.tann.dice.gameplay.phase.PhaseManager;
import com.tann.dice.gameplay.phase.gameplay.DamagePhase;
import com.tann.dice.gameplay.phase.gameplay.EnemyRollingPhase;
import com.tann.dice.gameplay.phase.gameplay.PlayerRollingPhase;
import com.tann.dice.gameplay.phase.gameplay.TargetingPhase;
import com.tann.dice.gameplay.save.SaveState;
import com.tann.dice.gameplay.save.settings.option.OptionLib;
import com.tann.dice.platform.audio.DefaultSoundHandler;
import com.tann.dice.platform.control.desktop.ItchControl;
import com.tann.dice.screens.dungeon.DungeonScreen;
import com.tann.dice.screens.dungeon.panels.entPanel.EntPanelCombat;
import com.tann.dice.statics.bullet.BulletStuff;
import com.tann.dice.util.FontWrapper;
import com.tann.dice.util.TannFont;
import com.tann.dice.util.tp.TP;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

/**
 * 真实游戏环境回放器（不修改 snd 目录）：
 * - 仅在每关开局加载一次 SaveState，战斗内 Turn 1 -> Turn 2+ 全程在同一 DungeonScreen 连续推进；
 * - 确保进入 TargetingPhase 后才执行出骰/施法，完整播放攻击、产魔、掉血与阵亡动画；
 * - 自动展开并定位真实的 AbilityHolder / AbilityActor，绘制精准高亮与指向连线。
 */
public class VisualReplayLauncher {

    private static volatile Ent previewSrcEnt = null;
    private static volatile Ent previewTgtEnt = null;
    private static volatile Actor previewAbilityActor = null;
    private static volatile Color previewColor = Color.GOLD;

    private static volatile String hudStatus = "正在初始化游戏...";
    private static volatile String hudDetail = "";
    private static volatile boolean paused = false;
    private static volatile boolean stepOnceRequested = false;
    private static volatile float speedMult = 1.0f;
    private static volatile JsonValue pendingSidesUp = null;
    private static volatile int currentLevelLoaded = -1;

    private static class ReplayOverlayActor extends Actor {
        private ShapeRenderer sr;

        ReplayOverlayActor() {
            setTouchable(Touchable.enabled);
            setBounds(0, 0, 1280, 760);
            addListener(new InputListener() {
                @Override
                public boolean touchDown(InputEvent event, float x, float y, int pointer, int button) {
                    if (getStage() == null) return false;
                    float topY = getStage().getHeight();
                    if (y < topY - 46f) return false;
                    float w = getStage().getWidth();
                    if (x >= w - 260 && x < w - 180) {
                        paused = !paused;
                        return true;
                    }
                    if (x >= w - 175 && x < w - 105) {
                        if (paused) stepOnceRequested = true;
                        return true;
                    }
                    if (x >= w - 100 && x < w - 10) {
                        if (speedMult < 0.8f) speedMult = 1.0f;
                        else if (speedMult < 1.5f) speedMult = 2.0f;
                        else speedMult = 0.5f;
                        return true;
                    }
                    return false;
                }
            });
        }

        @Override
        public Actor hit(float x, float y, boolean touchable) {
            if (getStage() != null && y >= getStage().getHeight() - 46f && x >= getStage().getWidth() - 265f) {
                return this;
            }
            return null;
        }

        @Override
        public void draw(Batch batch, float parentAlpha) {
            if (getStage() == null) return;
            float sw = getStage().getWidth();
            float sh = getStage().getHeight();
            setBounds(0, 0, sw, sh);

            if (Gdx.input.isKeyJustPressed(Input.Keys.SPACE)) paused = !paused;
            if (Gdx.input.isKeyJustPressed(Input.Keys.N) && paused) stepOnceRequested = true;
            if (Gdx.input.isKeyJustPressed(Input.Keys.NUM_1)) speedMult = 0.5f;
            if (Gdx.input.isKeyJustPressed(Input.Keys.NUM_2)) speedMult = 1.0f;
            if (Gdx.input.isKeyJustPressed(Input.Keys.NUM_3)) speedMult = 2.0f;

            if (sr == null) sr = new ShapeRenderer();
            DungeonScreen ds = DungeonScreen.get();

            batch.end();
            Gdx.gl.glEnable(GL20.GL_BLEND);
            sr.setProjectionMatrix(getStage().getCamera().combined);

            // 1. 怪物意图连线（半透明红色细线）
            if (ds != null && ds.getFightLog() != null) {
                Snapshot present = ds.getFightLog().getSnapshot(FightLog.Temporality.Present);
                if (present != null) {
                    sr.begin(ShapeRenderer.ShapeType.Line);
                    sr.setColor(1f, 0.25f, 0.25f, 0.45f);
                    for (EntState hs : present.getStates(true, false)) {
                        Ent hero = hs.getEnt();
                        List<Ent> targeters = present.getAllTargeters(hero, true);
                        if (targeters == null) continue;
                        for (Ent mon : targeters) {
                            if (mon == null || present.getState(mon).isDead()) continue;
                            drawCenterLine(mon.getEntPanel(), hero.getEntPanel());
                        }
                    }
                    sr.end();
                }
            }

            // 2. AI 当前动作高亮框与指向连线（来源英雄或真实 AbilityActor）
            Ent src = previewSrcEnt;
            Ent tgt = previewTgtEnt;
            Actor abAct = previewAbilityActor;
            if (src != null || tgt != null || abAct != null) {
                Actor srcActor = (src != null) ? src.getEntPanel() : abAct;
                EntPanelCombat tgtPanel = tgt != null ? tgt.getEntPanel() : null;

                sr.begin(ShapeRenderer.ShapeType.Line);
                Gdx.gl.glLineWidth(3f);
                sr.setColor(previewColor);

                if (srcActor != null && srcActor.getStage() != null) {
                    Vector2 sp = srcActor.localToStageCoordinates(new Vector2(0, 0));
                    sr.rect(sp.x - 2, sp.y - 2, srcActor.getWidth() + 4, srcActor.getHeight() + 4);
                }
                if (tgtPanel != null && tgtPanel.getStage() != null) {
                    Vector2 tp = tgtPanel.localToStageCoordinates(new Vector2(0, 0));
                    sr.rect(tp.x - 2, tp.y - 2, tgtPanel.getWidth() + 4, tgtPanel.getHeight() + 4);
                    if (srcActor != null && srcActor.getStage() != null) {
                        drawCenterLine(srcActor, tgtPanel);
                    }
                }
                Gdx.gl.glLineWidth(1f);
                sr.end();
            }

            // 3. 顶部半透明 AI 信息条与控制按钮底板
            sr.begin(ShapeRenderer.ShapeType.Filled);
            sr.setColor(0.05f, 0.06f, 0.10f, 0.78f);
            sr.rect(0, sh - 44f, sw, 44f);
            sr.setColor(paused ? new Color(0.75f, 0.35f, 0.2f, 0.9f) : new Color(0.2f, 0.55f, 0.35f, 0.9f));
            sr.rect(sw - 260, sh - 36f, 76, 28f);
            sr.setColor(paused ? new Color(0.25f, 0.45f, 0.75f, 0.9f) : new Color(0.25f, 0.25f, 0.3f, 0.5f));
            sr.rect(sw - 175, sh - 36f, 66, 28f);
            sr.setColor(0.32f, 0.36f, 0.50f, 0.9f);
            sr.rect(sw - 100, sh - 36f, 88, 28f);
            sr.end();

            Gdx.gl.glDisable(GL20.GL_BLEND);
            batch.begin();

            FontWrapper fw = FontWrapper.getFont();
            if (fw != null && (!fw.isTannFont() || TannFont.font != null)) {
                batch.setColor(Color.GOLD);
                fw.drawString(batch, hudStatus, 12f, sh - 18f);
                batch.setColor(Color.WHITE);
                fw.drawString(batch, hudDetail, 12f, sh - 34f);

                fw.drawString(batch, paused ? "继续(Space)" : "暂停(Space)", sw - 256f, sh - 26f);
                fw.drawString(batch, "单步(N)", sw - 166f, sh - 26f);
                fw.drawString(batch, String.format("倍速 %.1fx", speedMult), sw - 92f, sh - 26f);
            }
        }

        private void drawCenterLine(Actor a, Actor b) {
            if (a == null || b == null || a.getStage() == null || b.getStage() == null) return;
            Vector2 ca = a.localToStageCoordinates(new Vector2(a.getWidth() / 2f, a.getHeight() / 2f));
            Vector2 cb = b.localToStageCoordinates(new Vector2(b.getWidth() / 2f, b.getHeight() / 2f));
            sr.line(ca.x, ca.y, cb.x, cb.y);
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 1) {
            System.err.println("Usage: VisualReplayLauncher <path/to/file.replay.json> [delayMs=800]");
            System.exit(1);
        }
        Path replayPath = Paths.get(args[0]);
        long baseDelayMs = args.length >= 2 ? Long.parseLong(args[1]) : 800L;

        String raw = Files.readString(replayPath, StandardCharsets.UTF_8);
        JsonValue root = new JsonReader().parse(raw);
        String title = root.getString("title", "SND-Net Visual Replay");
        JsonValue eventsArr = root.get("events");
        List<JsonValue> events = new ArrayList<>();
        if (eventsArr != null) {
            for (JsonValue ev = eventsArr.child; ev != null; ev = ev.next) {
                events.add(ev);
            }
        }
        System.out.println("[VisualReplay] Loaded " + events.size() + " events from " + replayPath);

        ScheduledExecutorService exec = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "SND-Replay-Stepper");
            t.setDaemon(true);
            return t;
        });

        final int[] cursor = {0};
        final boolean[] started = {false};
        final boolean[] inPreview = {false};
        final long[] lastTickMs = {0L};
        final long[] extraWaitMs = {0L};

        exec.scheduleWithFixedDelay(() -> {
            if (Main.self() == null || Main.atlas == null || Main.stage == null) return;
            long now = System.currentTimeMillis();

            if (!started[0]) {
                started[0] = true;
                lastTickMs[0] = now;
                Gdx.app.postRunnable(VisualReplayLauncher::ensureOverlayOnTop);
                return;
            }

            if (paused && !stepOnceRequested) return;

            long stepInterval = (long) (Math.max(250L, baseDelayMs / 2) / speedMult) + extraWaitMs[0];
            if (!stepOnceRequested && (now - lastTickMs[0] < stepInterval)) return;

            // 等待战斗/阵亡/掷骰动画自然播完
            Phase curPhase = PhaseManager.get().getPhase();
            if (curPhase instanceof DamagePhase || curPhase instanceof EnemyRollingPhase) return;
            DungeonScreen ds = DungeonScreen.get();
            if (ds != null && ds.rollManager != null && !ds.rollManager.allDiceStopped()) return;

            if (pendingSidesUp != null) {
                JsonValue sidesToApply = pendingSidesUp;
                pendingSidesUp = null;
                Gdx.app.postRunnable(() -> applyLandedSides(sidesToApply));
                return;
            }

            if (cursor[0] >= events.size()) {
                clearPreview();
                hudStatus = title + " | [回放结束]";
                exec.shutdown();
                return;
            }

            extraWaitMs[0] = 0L;
            lastTickMs[0] = now;
            if (stepOnceRequested) stepOnceRequested = false;

            JsonValue ev = events.get(cursor[0]);
            String type = ev.getString("t", "");

            if ("TARGETING".equals(type) && ev.getInt("kind", 2) != 2) {
                // 必须先确认游戏处于 TargetingPhase（若还在掷骰阶段则先点 Done Rolling 并等一拍切换）
                if (curPhase instanceof PlayerRollingPhase) {
                    Gdx.app.postRunnable(() -> {
                        DungeonScreen d = DungeonScreen.get();
                        if (d != null) d.confirmClicked(true);
                    });
                    return;
                }
                if (!inPreview[0]) {
                    inPreview[0] = true;
                    Gdx.app.postRunnable(() -> previewEventOnRenderThread(title, ev));
                    return;
                } else {
                    inPreview[0] = false;
                    cursor[0]++;
                    Gdx.app.postRunnable(() -> executeEventOnRenderThread(title, ev));
                    return;
                }
            }

            cursor[0]++;
            if ("ROLL".equals(type) && ev.getInt("stop", 0) == 0) {
                extraWaitMs[0] = (long) (500L / speedMult);
            } else if ("TARGETING".equals(type) && ev.getInt("kind", 2) == 2) {
                extraWaitMs[0] = (long) (1100L / speedMult);
            }
            Gdx.app.postRunnable(() -> executeEventOnRenderThread(title, ev));
        }, 1500L, 50L, TimeUnit.MILLISECONDS);

        Lwjgl3ApplicationConfiguration cfg = new Lwjgl3ApplicationConfiguration();
        cfg.setForegroundFPS(60);
        cfg.setIdleFPS(60);
        cfg.setWindowedMode(1280, 760);
        cfg.setBackBufferConfig(8, 8, 8, 8, 16, 0, 16);
        cfg.setTitle(title);
        new Lwjgl3Application(new Main(new DefaultSoundHandler(), new ItchControl(), false), cfg);
    }

    private static void clearPreview() {
        previewSrcEnt = null;
        previewTgtEnt = null;
        previewAbilityActor = null;
    }

    private static void ensureOverlayOnTop() {
        if (Main.stage == null) return;
        for (Actor a : Main.stage.getActors()) {
            if (a instanceof ReplayOverlayActor) {
                a.toFront();
                return;
            }
        }
        ReplayOverlayActor overlay = new ReplayOverlayActor();
        Main.stage.addActor(overlay);
        overlay.toFront();
    }

    private static void previewEventOnRenderThread(String title, JsonValue ev) {
        ensureOverlayOnTop();
        DungeonScreen ds = DungeonScreen.get();
        if (ds == null || ds.getFightLog() == null || ds.targetingManager == null) return;
        Snapshot present = ds.getFightLog().getSnapshot(FightLog.Temporality.Present);
        if (present == null) return;

        ResolvedTarget rt = resolveTarget(ds, present, ev);
        if (rt == null) return;

        if (rt.ability != null && ds.abilityHolder != null) {
            ds.slideSpellHolder(AbilityHolder.TuckState.OnScreen, true);
            ds.abilityHolder.selectForCast(rt.ability);
        } else {
            ds.targetingManager.setSelectedTargetable(rt.targetable);
        }

        previewSrcEnt = rt.srcEnt;
        previewTgtEnt = rt.tgtEnt;
        previewAbilityActor = rt.abilityActor;
        previewColor = (rt.ability != null) ? Color.CYAN : Color.GOLD;

        String text = ev.getString("text", "");
        float val = ev.getFloat("val", 0f);
        float pwin = ev.getFloat("pwin", 0f);
        hudStatus = String.format("[瞄准] V=%+.3f  P_win=%.1f%%", val, pwin * 100f);
        hudDetail = text;
        Gdx.graphics.setTitle(title + " | " + hudStatus + " | " + text);
    }

    private static void executeEventOnRenderThread(String title, JsonValue ev) {
        clearPreview();
        ensureOverlayOnTop();
        String type = ev.getString("t", "");

        if ("STATE".equals(type)) {
            int lvl = ev.getInt("lvl", 1);
            int turn = ev.getInt("turn", 1);
            String paste = ev.getString("paste", "");
            if (paste.isEmpty()) return;

            if (lvl != currentLevelLoaded) {
                // 仅在进入新关卡时加载一次，避免战斗中重建屏幕打断攻击/死亡动画
                if (OptionLib.FONT.c() != 5) {
                    OptionLib.FONT.setValue(5, false);
                }
                if (BulletStuff.cam == null) {
                    BulletStuff.init();
                }
                SaveState ss = SaveState.loadPasteModeString(paste, false);
                if (ss != null) {
                    currentLevelLoaded = lvl;
                    ss.start();
                    ensureOverlayOnTop();
                }
            } else {
                // 同一关的第 2+ 回合：不重建屏幕，只就地同步录像中该回合的骰面索引
                SaveState ss = SaveState.loadPasteModeString(paste, false);
                DungeonScreen ds = DungeonScreen.get();
                if (ss != null && ss.sides != null && ds != null && ds.getFightLog() != null) {
                    applySerializedSides(ds, ss.sides);
                }
            }
            hudStatus = String.format("第 %d/20 关 | Turn %d", lvl, turn);
            hudDetail = "新回合开始，等待 AI 决策...";
            Gdx.graphics.setTitle(title + " | " + hudStatus);
            return;
        }

        String text = ev.getString("text", "");
        float val = ev.getFloat("val", 0f);
        float pwin = ev.getFloat("pwin", 0f);
        hudStatus = String.format("V=%+.3f  P_win=%.1f%%", val, pwin * 100f);
        hudDetail = text;
        Gdx.graphics.setTitle(title + " | " + hudStatus + " | " + text);

        DungeonScreen ds = DungeonScreen.get();
        if (ds == null || ds.getFightLog() == null) return;

        if ("ROLL".equals(type)) {
            int stop = ev.getInt("stop", 0);
            if (stop == 1) {
                if (PhaseManager.get().getPhase() instanceof PlayerRollingPhase) {
                    ds.confirmClicked(true);
                }
                return;
            }
            JsonValue lockArr = ev.get("lock");
            Snapshot present = ds.getFightLog().getSnapshot(FightLog.Temporality.Present);
            if (present != null && lockArr != null) {
                List<EntState> heroes = present.getStates(true, false);
                int idx = 0;
                for (JsonValue lv = lockArr.child; lv != null && idx < heroes.size(); lv = lv.next, idx++) {
                    boolean lock = lv.asInt() == 1;
                    heroes.get(idx).getEnt().getDie().setState(lock ? Die.DieState.Locked : Die.DieState.Stopped);
                }
            }
            if (ds.rollManager != null) {
                pendingSidesUp = ev.get("sides_up");
                ds.rollManager.requestPlayerRoll();
            }
            return;
        }

        if (!"TARGETING".equals(type) || ds.targetingManager == null) return;

        int kind = ev.getInt("kind", 2);
        if (kind == 2) {
            if (PhaseManager.get().getPhase() instanceof PlayerRollingPhase) {
                ds.confirmClicked(true);
            }
            if (PhaseManager.get().getPhase() instanceof TargetingPhase) {
                ds.confirmClicked(true);
            }
            return;
        }

        Snapshot present = ds.getFightLog().getSnapshot(FightLog.Temporality.Present);
        if (present == null) return;
        ResolvedTarget rt = resolveTarget(ds, present, ev);
        if (rt != null) {
            // 使用真实 clicked/target 在 TargetingPhase 下执行，完整播放扣血/加魔/死亡动画
            ds.targetingManager.target(rt.tgtEnt, rt.targetable);
        }
    }

    private static void applySerializedSides(DungeonScreen ds, String sidesHex) {
        Snapshot present = ds.getFightLog().getSnapshot(FightLog.Temporality.Present);
        if (present == null) return;
        List<EntState> all = new ArrayList<>();
        all.addAll(present.getStates(true, null));
        all.addAll(present.getStates(false, null));
        for (int i = 0; i < Math.min(all.size(), sidesHex.length()); i++) {
            int sideIdx = Character.digit(sidesHex.charAt(i), 16);
            if (sideIdx >= 0 && sideIdx < 6) {
                all.get(i).getEnt().getDie().setSide(sideIdx);
            }
        }
        ds.getFightLog().somethingChangedAllSnapshots();
    }

    private static void applyLandedSides(JsonValue sidesArr) {
        DungeonScreen ds = DungeonScreen.get();
        if (ds == null || ds.getFightLog() == null || sidesArr == null) return;
        Snapshot present = ds.getFightLog().getSnapshot(FightLog.Temporality.Present);
        if (present == null) return;
        List<EntState> heroes = present.getStates(true, null);
        int idx = 0;
        for (JsonValue sv = sidesArr.child; sv != null && idx < heroes.size(); sv = sv.next, idx++) {
            int sideIdx = sv.asInt();
            if (sideIdx >= 0 && sideIdx < 6) {
                heroes.get(idx).getEnt().getDie().setSide(sideIdx);
            }
        }
        ds.getFightLog().somethingChangedAllSnapshots();
    }

    private static class ResolvedTarget {
        final Targetable targetable;
        final Ent srcEnt;
        final Ent tgtEnt;
        final Ability ability;
        final Actor abilityActor;

        ResolvedTarget(Targetable targetable, Ent srcEnt, Ent tgtEnt, Ability ability, Actor abilityActor) {
            this.targetable = targetable;
            this.srcEnt = srcEnt;
            this.tgtEnt = tgtEnt;
            this.ability = ability;
            this.abilityActor = abilityActor;
        }
    }

    private static ResolvedTarget resolveTarget(DungeonScreen ds, Snapshot present, JsonValue ev) {
        List<EntState> heroes = present.getStates(true, null);
        List<EntState> monsters = present.getStates(false, null);

        Targetable targetable = null;
        Ent srcEnt = null;
        Ability ability = null;
        Actor abilityActor = null;
        int kind = ev.getInt("kind", 2);
        int src = ev.getInt("src", 0);
        if (kind == 0) {
            if (src >= 0 && src < heroes.size()) {
                Hero h = (Hero) heroes.get(src).getEnt();
                srcEnt = h;
                targetable = h.getDie().getTargetable();
            }
        } else if (kind == 1) {
            List<Ability> avail = new ArrayList<>();
            for (TP<Ability, Boolean> tp : SpellUtils.getAvailableSpells(present)) {
                if (present.isAbilityAvailable(tp.a)) {
                    avail.add(tp.a);
                }
            }
            if (src >= 0 && src < avail.size()) {
                ability = avail.get(src);
                targetable = ability;
                if (ds.abilityHolder != null) {
                    for (Actor child : ds.abilityHolder.getChildren()) {
                        if (child instanceof AbilityActor) {
                            abilityActor = child;
                            break;
                        }
                    }
                    if (abilityActor == null) abilityActor = ds.abilityHolder;
                }
            }
        }
        if (targetable == null) return null;

        Ent tgtEnt = null;
        int tt = ev.getInt("tgt_type", 0);
        int ti = ev.getInt("tgt_idx", -1);
        if (tt == 1 && ti >= 0 && ti < heroes.size()) {
            tgtEnt = heroes.get(ti).getEnt();
        } else if (tt == 2 && ti >= 0 && ti < monsters.size()) {
            tgtEnt = monsters.get(ti).getEnt();
        }
        return new ResolvedTarget(targetable, srcEnt, tgtEnt, ability, abilityActor);
    }
}
