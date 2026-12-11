import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3Application;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3ApplicationConfiguration;
import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.graphics.GL20;
import com.badlogic.gdx.graphics.g2d.Batch;
import com.badlogic.gdx.graphics.glutils.ShapeRenderer;
import com.badlogic.gdx.math.Vector2;
import com.badlogic.gdx.scenes.scene2d.Actor;
import com.badlogic.gdx.scenes.scene2d.Touchable;
import com.badlogic.gdx.utils.JsonReader;
import com.badlogic.gdx.utils.JsonValue;
import com.tann.dice.Main;
import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.effect.targetable.Targetable;
import com.tann.dice.gameplay.effect.targetable.ability.Ability;
import com.tann.dice.gameplay.effect.targetable.ability.spell.SpellUtils;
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
import com.tann.dice.platform.audio.DefaultSoundHandler;
import com.tann.dice.platform.control.desktop.ItchControl;
import com.tann.dice.screens.dungeon.DungeonScreen;
import com.tann.dice.screens.dungeon.panels.entPanel.EntPanelCombat;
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
 * 非侵入式游戏内视觉回放启动器（完全独立于 snd 源码目录）。
 * 支持：
 * 1. 行动前高亮来源英雄/技能并短暂绘制指向目标的连线；
 * 2. 绘制怪物掷骰后的攻击意图连线；
 * 3. 自然触发玩家回合结束，完整播放敌方攻击与阵亡动画后再同步下一回合状态。
 */
public class VisualReplayLauncher {

    private static volatile Ent previewSrcEnt = null;
    private static volatile Ent previewTgtEnt = null;
    private static volatile boolean previewIsSpell = false;
    private static volatile Color previewColor = Color.GOLD;

    /** 在 Main.stage 顶层绘制 AI 指向连线、来源高亮框与怪物意图连线 */
    private static class ReplayOverlayActor extends Actor {
        private ShapeRenderer sr;

        ReplayOverlayActor() {
            setTouchable(Touchable.disabled);
        }

        @Override
        public void draw(Batch batch, float parentAlpha) {
            DungeonScreen ds = DungeonScreen.get();
            if (ds == null || ds.getFightLog() == null) return;
            if (sr == null) {
                sr = new ShapeRenderer();
            }

            batch.end();
            Gdx.gl.glEnable(GL20.GL_BLEND);
            sr.setProjectionMatrix(getStage().getCamera().combined);

            // 1. 绘制怪物攻击意图连线（半透明红色细线）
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

            // 2. 绘制 AI 当前动作的高亮框与指向目标连线
            Ent src = previewSrcEnt;
            Ent tgt = previewTgtEnt;
            if (src != null || tgt != null || previewIsSpell) {
                EntPanelCombat srcPanel = src != null ? src.getEntPanel() : null;
                EntPanelCombat tgtPanel = tgt != null ? tgt.getEntPanel() : null;

                sr.begin(ShapeRenderer.ShapeType.Line);
                Gdx.gl.glLineWidth(3f);
                sr.setColor(previewColor);

                if (srcPanel != null) {
                    Vector2 sp = srcPanel.localToStageCoordinates(new Vector2(0, 0));
                    sr.rect(sp.x - 2, sp.y - 2, srcPanel.getWidth() + 4, srcPanel.getHeight() + 4);
                } else if (previewIsSpell) {
                    // 法术/战术高亮屏幕中下部技能栏提示框
                    float sw = getStage().getWidth();
                    sr.rect(sw * 0.35f, 18f, sw * 0.30f, 64f);
                }

                if (tgtPanel != null) {
                    Vector2 tp = tgtPanel.localToStageCoordinates(new Vector2(0, 0));
                    sr.rect(tp.x - 2, tp.y - 2, tgtPanel.getWidth() + 4, tgtPanel.getHeight() + 4);
                    if (srcPanel != null) {
                        drawCenterLine(srcPanel, tgtPanel);
                    } else if (previewIsSpell) {
                        float sw = getStage().getWidth();
                        Vector2 tc = tgtPanel.localToStageCoordinates(new Vector2(tgtPanel.getWidth() / 2f, tgtPanel.getHeight() / 2f));
                        sr.line(sw * 0.5f, 65f, tc.x, tc.y);
                    }
                }
                Gdx.gl.glLineWidth(1f);
                sr.end();
            }

            Gdx.gl.glDisable(GL20.GL_BLEND);
            batch.begin();
        }

        private void drawCenterLine(EntPanelCombat a, EntPanelCombat b) {
            if (a == null || b == null) return;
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
        long delayMs = args.length >= 2 ? Long.parseLong(args[1]) : 800L;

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
        final long[] waitUntilMs = {0L};

        exec.scheduleWithFixedDelay(() -> {
            if (Main.self() == null || Main.atlas == null || Main.stage == null) return;
            long now = System.currentTimeMillis();
            if (now < waitUntilMs[0]) return;

            if (!started[0]) {
                started[0] = true;
                Gdx.app.postRunnable(() -> {
                    ReplayOverlayActor overlay = new ReplayOverlayActor();
                    Main.stage.addActor(overlay);
                    overlay.toFront();
                });
                System.out.println("[VisualReplay] Game initialized. Starting playback...");
                return;
            }

            // 若上一回合还在播放攻击/阵亡动画，等待其自然播完
            Phase curPhase = PhaseManager.get().getPhase();
            if (curPhase instanceof DamagePhase || curPhase instanceof EnemyRollingPhase) {
                return;
            }

            if (cursor[0] >= events.size()) {
                clearPreview();
                Gdx.app.postRunnable(() -> Gdx.graphics.setTitle(title + " | [回放结束]"));
                exec.shutdown();
                return;
            }

            JsonValue ev = events.get(cursor[0]);
            String type = ev.getString("t", "");

            if ("TARGETING".equals(type) && ev.getInt("kind", 2) != 2) {
                if (!inPreview[0]) {
                    // 第一拍：高亮来源英雄/魔法并绘制指向目标连线
                    inPreview[0] = true;
                    Gdx.app.postRunnable(() -> previewEventOnRenderThread(title, ev));
                    return;
                } else {
                    // 第二拍：真正执行点击/攻击/施法并触发游戏内动画
                    inPreview[0] = false;
                    cursor[0]++;
                    Gdx.app.postRunnable(() -> executeEventOnRenderThread(title, ev));
                    return;
                }
            }

            cursor[0]++;
            if ("TARGETING".equals(type) && ev.getInt("kind", 2) == 2) {
                // END_TURN：触发真实回合结束以播放怪物攻击与阵亡动画，并多留一点动画时间
                waitUntilMs[0] = now + Math.max(900L, delayMs);
            }
            Gdx.app.postRunnable(() -> executeEventOnRenderThread(title, ev));
        }, 1500L, Math.max(200L, delayMs / 2), TimeUnit.MILLISECONDS);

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
        previewIsSpell = false;
    }

    private static void previewEventOnRenderThread(String title, JsonValue ev) {
        DungeonScreen ds = DungeonScreen.get();
        if (ds == null || ds.getFightLog() == null || ds.targetingManager == null) return;
        Snapshot present = ds.getFightLog().getSnapshot(FightLog.Temporality.Present);
        if (present == null) return;

        // 若还在掷骰阶段，先切到出骰阶段以便高亮目标
        if (PhaseManager.get().getPhase() instanceof PlayerRollingPhase) {
            ds.confirmClicked(true);
        }

        ResolvedTarget rt = resolveTarget(present, ev);
        if (rt == null) return;

        ds.targetingManager.setSelectedTargetable(rt.targetable);
        previewSrcEnt = rt.srcEnt;
        previewTgtEnt = rt.tgtEnt;
        previewIsSpell = (ev.getInt("kind", 0) == 1);
        previewColor = previewIsSpell ? Color.CYAN : Color.GOLD;

        if (Main.stage != null) {
            for (Actor a : Main.stage.getActors()) {
                if (a instanceof ReplayOverlayActor) a.toFront();
            }
        }

        String text = ev.getString("text", "");
        float val = ev.getFloat("val", 0f);
        float pwin = ev.getFloat("pwin", 0f);
        Gdx.graphics.setTitle(String.format("%s | [瞄准] V=%+.3f P_win=%.1f%% | %s", title, val, pwin * 100f, text));
    }

    private static void executeEventOnRenderThread(String title, JsonValue ev) {
        clearPreview();
        String type = ev.getString("t", "");
        if ("STATE".equals(type)) {
            int lvl = ev.getInt("lvl", 1);
            int turn = ev.getInt("turn", 1);
            String paste = ev.getString("paste", "");
            if (!paste.isEmpty()) {
                SaveState ss = SaveState.loadPasteModeString(paste, true);
                if (ss != null) {
                    ss.start();
                    Gdx.graphics.setTitle(title + " | 第 " + lvl + " 关 Turn " + turn);
                }
            }
            return;
        }

        String text = ev.getString("text", "");
        float val = ev.getFloat("val", 0f);
        float pwin = ev.getFloat("pwin", 0f);
        Gdx.graphics.setTitle(String.format("%s | V=%+.3f P_win=%.1f%% | %s", title, val, pwin * 100f, text));
        System.out.println(String.format("[Replay] V=%+.3f P_win=%.1f%% | %s", val, pwin * 100f, text));

        if (!"TARGETING".equals(type)) return;
        DungeonScreen ds = DungeonScreen.get();
        if (ds == null || ds.getFightLog() == null || ds.targetingManager == null) return;

        int kind = ev.getInt("kind", 2);
        if (kind == 2) {
            // 触发真实结束回合，完整播放怪物攻击与英雄/怪物阵亡动画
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
        ResolvedTarget rt = resolveTarget(present, ev);
        if (rt != null) {
            ds.targetingManager.target(rt.tgtEnt, rt.targetable);
        }
    }

    private static class ResolvedTarget {
        final Targetable targetable;
        final Ent srcEnt;
        final Ent tgtEnt;

        ResolvedTarget(Targetable targetable, Ent srcEnt, Ent tgtEnt) {
            this.targetable = targetable;
            this.srcEnt = srcEnt;
            this.tgtEnt = tgtEnt;
        }
    }

    private static ResolvedTarget resolveTarget(Snapshot present, JsonValue ev) {
        List<EntState> heroes = present.getStates(true, null);
        List<EntState> monsters = present.getStates(false, null);

        Targetable targetable = null;
        Ent srcEnt = null;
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
                targetable = avail.get(src);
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
        return new ResolvedTarget(targetable, srcEnt, tgtEnt);
    }
}
