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
import com.tann.dice.Main;
import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.EntSize;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.die.Die;
import com.tann.dice.gameplay.content.ent.type.HeroCol;
import com.tann.dice.gameplay.content.ent.type.HeroType;
import com.tann.dice.gameplay.content.item.Item;
import com.tann.dice.gameplay.context.DungeonContext;
import com.tann.dice.gameplay.context.config.ContextConfig;
import com.tann.dice.gameplay.effect.eff.Eff;
import com.tann.dice.gameplay.effect.eff.EffType;
import com.tann.dice.gameplay.effect.eff.keyword.Keyword;
import com.tann.dice.gameplay.effect.targetable.DieTargetable;
import com.tann.dice.gameplay.effect.targetable.Targetable;
import com.tann.dice.gameplay.effect.targetable.ability.Ability;
import com.tann.dice.gameplay.effect.targetable.ability.spell.Spell;
import com.tann.dice.gameplay.effect.targetable.ability.spell.SpellUtils;
import com.tann.dice.gameplay.effect.targetable.ability.tactic.Tactic;
import com.tann.dice.gameplay.effect.targetable.ability.ui.AbilityActor;
import com.tann.dice.gameplay.effect.targetable.ability.ui.AbilityHolder;
import com.tann.dice.gameplay.fightLog.EntSideState;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.FightLog;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.mode.Mode;
import com.tann.dice.gameplay.modifier.Modifier;
import com.tann.dice.gameplay.phase.Phase;
import com.tann.dice.gameplay.phase.PhaseManager;
import com.tann.dice.gameplay.phase.endPhase.runEnd.RunEndPhase;
import com.tann.dice.gameplay.phase.gameplay.DamagePhase;
import com.tann.dice.gameplay.phase.gameplay.EnemyRollingPhase;
import com.tann.dice.gameplay.phase.gameplay.PlayerRollingPhase;
import com.tann.dice.gameplay.phase.gameplay.TargetingPhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.ChoicePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.Choosable;
import com.tann.dice.gameplay.save.settings.option.OptionLib;
import com.tann.dice.gameplay.trigger.personal.Personal;
import com.tann.dice.platform.audio.DefaultSoundHandler;
import com.tann.dice.platform.control.desktop.ItchControl;
import com.tann.dice.screens.dungeon.DungeonScreen;
import com.tann.dice.screens.dungeon.TargetingManager;
import com.tann.dice.screens.dungeon.panels.entPanel.EntPanelCombat;
import com.tann.dice.statics.bullet.BulletStuff;
import com.tann.dice.util.FontWrapper;
import com.tann.dice.util.TannFont;
import com.tann.dice.util.tp.TP;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;

/**
 * 路线 A：AI 实时接管真实游戏窗口（不修改 snd 目录）。
 * 启动完整原生桌面游戏，通过 stdin/stdout NDJSON 实时向 Python 发送当前游戏界面状态，
 * 并像真人玩家一样点击骰子、施放法术/战术、结束回合与选择战后奖励，完整呈现原版全部 UI 与动画。
 */
public class LivePlayLauncher {

    private static volatile Ent previewSrcEnt = null;
    private static volatile Ent previewTgtEnt = null;
    private static volatile Actor previewAbilityActor = null;
    private static volatile Color previewColor = Color.GOLD;

    private static volatile String hudStatus = "AI 实时观战模式准备中...";
    private static volatile String hudDetail = "等待 Python 模型连接";
    private static volatile boolean paused = false;
    private static volatile boolean stepOnceRequested = false;
    private static volatile float speedMult = 1.0f;

    private static final List<LegalAction> cachedLegalActions = new ArrayList<>();
    private static volatile DungeonContext liveCtx = null;

    private static class LegalAction {
        final int kind; // 0=USE_DIE, 1=CAST_ABILITY, 2=END_TURN
        final Targetable targetable;
        final Ent target;

        LegalAction(int kind, Targetable targetable, Ent target) {
            this.kind = kind;
            this.targetable = targetable;
            this.target = target;
        }
    }

    /** 顶层 HUD 与 AI 瞄准连线绘制 Actor */
    private static class LiveOverlayActor extends Actor {
        private ShapeRenderer sr;

        LiveOverlayActor() {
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
            batch.end();
            Gdx.gl.glEnable(GL20.GL_BLEND);
            sr.setProjectionMatrix(getStage().getCamera().combined);

            // 绘制 AI 瞄准高亮框与指向连线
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
                        Vector2 ca = srcActor.localToStageCoordinates(new Vector2(srcActor.getWidth() / 2f, srcActor.getHeight() / 2f));
                        Vector2 cb = tgtPanel.localToStageCoordinates(new Vector2(tgtPanel.getWidth() / 2f, tgtPanel.getHeight() / 2f));
                        sr.line(ca.x, ca.y, cb.x, cb.y);
                    }
                }
                Gdx.gl.glLineWidth(1f);
                sr.end();
            }

            // 顶部 AI 解说栏与播控按钮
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
    }

    public static void main(String[] args) throws Exception {
        final long baseDelayMs = args.length >= 1 ? Long.parseLong(args[0]) : 700L;
        PrintStream ipcOut = System.out;
        System.setOut(System.err);

        Thread ipcThread = new Thread(() -> runIpcLoop(ipcOut, baseDelayMs), "SND-LivePlay-IPC");
        ipcThread.setDaemon(true);
        ipcThread.start();

        Lwjgl3ApplicationConfiguration cfg = new Lwjgl3ApplicationConfiguration();
        cfg.setForegroundFPS(60);
        cfg.setIdleFPS(60);
        cfg.setWindowedMode(1280, 760);
        cfg.setBackBufferConfig(8, 8, 8, 8, 16, 0, 16);
        cfg.setTitle("SND-Net AI 实时游玩观战");
        new Lwjgl3Application(new Main(new DefaultSoundHandler(), new ItchControl(), false), cfg);
    }

    private static void runIpcLoop(PrintStream ipcOut, long baseDelayMs) {
        try {
            // 等待桌面游戏初始化完毕
            while (true) {
                try {
                    if (Gdx.app != null && Main.self() != null && Main.atlas != null && Main.stage != null) {
                        break;
                    }
                } catch (Exception ignored) {
                    // Lwjgl3Application 尚未创建窗口时 Main.self() 可能抛 NPE
                }
                Thread.sleep(100);
            }
            runOnRenderAndWait(() -> {
                if (Main.self().masterStats != null && Main.self().masterStats.getUnlockManager() != null) {
                    Main.self().masterStats.getUnlockManager().unlockAll();
                }
                if (OptionLib.FONT.c() != 5) {
                    OptionLib.FONT.setValue(5, false);
                }
                if (BulletStuff.cam == null) {
                    BulletStuff.init();
                }
                ensureOverlayOnTop();
            });

            BufferedReader reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
            BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(ipcOut, StandardCharsets.UTF_8));

            String line;
            while ((line = reader.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                String resp = handleCommand(line, baseDelayMs);
                writer.write(resp);
                writer.write('\n');
                writer.flush();
                if (line.contains("\"quit\"")) {
                    Gdx.app.postRunnable(() -> Gdx.app.exit());
                    break;
                }
            }
        } catch (Exception e) {
            System.err.println("[LivePlayLauncher] IPC error: " + e.getMessage());
            e.printStackTrace(System.err);
        }
    }

    private static String handleCommand(String jsonLine, long baseDelayMs) throws Exception {
        String cmd = extractString(jsonLine, "cmd", "");
        switch (cmd) {
            case "hello":
                return buildHelloJson();
            case "start_run": {
                int diff = extractInt(jsonLine, "difficulty", 2);
                runOnRenderAndWait(() -> {
                    ContextConfig cfg = Mode.CLASSIC.getConfigs().get(diff);
                    DungeonContext ctx = cfg.makeContext();
                    liveCtx = ctx;
                    DungeonScreen ds = new DungeonScreen(ctx);
                    Main.self().setScreen(ds);
                    ds.startGame(false);
                    ensureOverlayOnTop();
                });
                waitUntilActionable(baseDelayMs);
                return buildObsJson();
            }
            case "wait_obs":
                waitUntilActionable(baseDelayMs);
                return buildObsJson();
            case "act":
                return executeAction(jsonLine, baseDelayMs);
            case "quit":
                return "{\"ok\":true}";
            default:
                return "{\"error\":\"unknown cmd\"}";
        }
    }

    private static final boolean SKIP_OPTIONAL_TWEAKS =
            !"0".equals(System.getenv("SND_SKIP_OPTIONAL_TWEAKS"));

    private static boolean isOptionalTweakChoice(ChoicePhase cp) {
        List<Choosable> opts = cp.getOptions();
        if (opts == null || opts.isEmpty()) return false;
        boolean hasModifier = false;
        for (Choosable c : opts) {
            if (c instanceof Modifier) {
                hasModifier = true;
            } else if (!"skip".equals(c.getName())) {
                return false;
            }
        }
        if (!hasModifier) return false;
        try {
            Field typeField = ChoicePhase.class.getDeclaredField("choiceType");
            typeField.setAccessible(true);
            Object choiceType = typeField.get(cp);
            Field styleField = choiceType.getClass().getDeclaredField("cs");
            styleField.setAccessible(true);
            return "Optional".equals(String.valueOf(styleField.get(choiceType)));
        } catch (Exception ignored) {
            return false;
        }
    }

    private static void skipOptionalTweakChoice(ChoicePhase cp) {
        try {
            Method choose = ChoicePhase.class.getDeclaredMethod("choose", List.class, boolean.class);
            choose.setAccessible(true);
            choose.invoke(cp, Collections.emptyList(), true);
        } catch (Exception e) {
            List<Choosable> opts = cp.getOptions();
            if (liveCtx != null && opts != null) {
                for (Choosable c : opts) {
                    c.onReject(liveCtx);
                }
            }
            PhaseManager.get().popPhase(ChoicePhase.class);
        }
    }

    private static void waitUntilActionable(long baseDelayMs) throws InterruptedException {
        while (true) {
            // 若用户点了暂停，阻塞等待继续或单步
            while (paused && !stepOnceRequested) {
                Thread.sleep(50);
            }
            if (stepOnceRequested) {
                stepOnceRequested = false;
                break;
            }

            AtomicReference<Boolean> ready = new AtomicReference<>(false);
            try {
                runOnRenderAndWait(() -> {
                    ensureOverlayOnTop();
                    Phase p = PhaseManager.get().getPhase();
                    if (p instanceof ChoicePhase && SKIP_OPTIONAL_TWEAKS
                            && isOptionalTweakChoice((ChoicePhase) p)) {
                        skipOptionalTweakChoice((ChoicePhase) p);
                        return;
                    }
                    if (p instanceof RunEndPhase) {
                        ready.set(true);
                        return;
                    }
                    DungeonScreen ds = DungeonScreen.get();
                    if (ds == null || ds.getFightLog() == null) return;
                    if (p instanceof DamagePhase || p instanceof EnemyRollingPhase) return;
                    if (ds.rollManager != null && !ds.rollManager.allDiceStopped()) return;
                    if (ds.getFightLog().anyHidingVisual()) return;
                    if (p instanceof PlayerRollingPhase || p instanceof TargetingPhase || p instanceof ChoicePhase) {
                        ready.set(true);
                    }
                });
            } catch (Exception ignored) {}

            if (ready.get()) {
                long wait = (long) (Math.max(120L, baseDelayMs / 2) / speedMult);
                Thread.sleep(wait);
                return;
            }
            Thread.sleep(60);
        }
    }

    private static String executeAction(String jsonLine, long baseDelayMs) throws Exception {
        String kindStr = extractString(jsonLine, "kind", "");
        String text = extractString(jsonLine, "text", "");
        float val = extractFloat(jsonLine, "val", 0f);
        float pwin = extractFloat(jsonLine, "pwin", 0f);

        if ("ROLL".equals(kindStr)) {
            int stop = extractInt(jsonLine, "stop", 0);
            boolean[] lock = extractBoolArray(jsonLine, "lock", 16);
            runOnRenderAndWait(() -> {
                ensureOverlayOnTop();
                hudStatus = String.format("V=%+.3f  P_win=%.1f%%", val, pwin * 100f);
                hudDetail = text;
                DungeonScreen ds = DungeonScreen.get();
                if (ds == null) return;
                if (stop == 1) {
                    if (PhaseManager.get().getPhase() instanceof PlayerRollingPhase) {
                        ds.confirmClicked(true);
                    }
                } else {
                    Snapshot present = ds.getFightLog().getSnapshot(FightLog.Temporality.Present);
                    if (present != null) {
                        List<EntState> heroes = present.getStates(true, false);
                        for (int i = 0; i < heroes.size() && i < lock.length; i++) {
                            heroes.get(i).getEnt().getDie().setState(lock[i] ? Die.DieState.Locked : Die.DieState.Stopped);
                        }
                    }
                    if (ds.rollManager != null) {
                        ds.rollManager.requestPlayerRoll();
                    }
                }
            });
            if (stop == 0) {
                Thread.sleep((long) (500L / speedMult));
            }
            waitUntilActionable(baseDelayMs);
            return buildObsJson();
        }

        // ACTION (ChoicePhase or TARGETING)
        int actIdx = extractInt(jsonLine, "act_idx", 0);
        AtomicReference<Phase> curPhaseRef = new AtomicReference<>();
        runOnRenderAndWait(() -> curPhaseRef.set(PhaseManager.get().getPhase()));
        Phase curPhase = curPhaseRef.get();

        if (curPhase instanceof ChoicePhase) {
            if (SKIP_OPTIONAL_TWEAKS && isOptionalTweakChoice((ChoicePhase) curPhase)) {
                runOnRenderAndWait(() -> {
                    Phase live = PhaseManager.get().getPhase();
                    if (live instanceof ChoicePhase) {
                        skipOptionalTweakChoice((ChoicePhase) live);
                    }
                });
                waitUntilActionable(baseDelayMs);
                return buildObsJson();
            }
            runOnRenderAndWait(() -> {
                ensureOverlayOnTop();
                hudStatus = String.format("V=%+.3f  P_win=%.1f%%", val, pwin * 100f);
                hudDetail = text;
                ChoicePhase cp = (ChoicePhase) PhaseManager.get().getPhase();
                List<Choosable> opts = cp.getOptions();
                if (opts != null && !opts.isEmpty()) {
                    int safe = Math.max(0, Math.min(actIdx, opts.size() - 1));
                    Choosable chosen = opts.get(safe);
                    DungeonContext ctx = liveCtx;
                    if (ctx != null) {
                        chosen.onChoose(ctx, 0);
                        for (int i = 0; i < opts.size(); i++) {
                            if (i != safe) opts.get(i).onReject(ctx);
                        }
                        if (chosen instanceof Item) {
                            autoEquipBestItem(ctx, (Item) chosen);
                        }
                    }
                    PhaseManager.get().popPhase(ChoicePhase.class);
                }
            });
            waitUntilActionable(baseDelayMs);
            return buildObsJson();
        }

        // TARGETING: 两拍制（高亮+连线 -> 真实点击触发动画）
        if (actIdx >= 0 && actIdx < cachedLegalActions.size()) {
            LegalAction la = cachedLegalActions.get(actIdx);
            if (la.kind != 2) {
                runOnRenderAndWait(() -> {
                    ensureOverlayOnTop();
                    DungeonScreen ds = DungeonScreen.get();
                    if (ds == null || ds.targetingManager == null) return;
                    if (la.kind == 1 && la.targetable instanceof Ability && ds.abilityHolder != null) {
                        ds.slideSpellHolder(AbilityHolder.TuckState.OnScreen, true);
                        ds.abilityHolder.selectForCast((Ability) la.targetable);
                        previewAbilityActor = findAbilityActor(ds.abilityHolder);
                        previewSrcEnt = null;
                        previewColor = Color.CYAN;
                    } else if (la.kind == 0) {
                        ds.targetingManager.setSelectedTargetable(la.targetable);
                        previewSrcEnt = la.targetable.getSource();
                        previewAbilityActor = null;
                        previewColor = Color.GOLD;
                    }
                    previewTgtEnt = la.target;
                    hudStatus = String.format("[瞄准] V=%+.3f  P_win=%.1f%%", val, pwin * 100f);
                    hudDetail = text;
                });
                Thread.sleep((long) (Math.max(220L, baseDelayMs / 2) / speedMult));
            }

            runOnRenderAndWait(() -> {
                previewSrcEnt = null;
                previewTgtEnt = null;
                previewAbilityActor = null;
                hudStatus = String.format("V=%+.3f  P_win=%.1f%%", val, pwin * 100f);
                hudDetail = text;
                DungeonScreen ds = DungeonScreen.get();
                if (ds == null || ds.targetingManager == null) return;
                if (la.kind == 2) {
                    if (PhaseManager.get().getPhase() instanceof TargetingPhase) {
                        ds.confirmClicked(true);
                    }
                } else {
                    ds.targetingManager.target(la.target, la.targetable);
                }
            });
            if (la.kind == 2) {
                Thread.sleep((long) (900L / speedMult));
            }
        }
        waitUntilActionable(baseDelayMs);
        return buildObsJson();
    }

    private static Actor findAbilityActor(AbilityHolder holder) {
        for (Actor c : holder.getChildren()) {
            if (c instanceof AbilityActor) return c;
        }
        return holder;
    }

    private static void autoEquipBestItem(DungeonContext ctx, Item item) {
        if (ctx == null || ctx.getParty() == null || item == null) return;
        for (Hero h : ctx.getParty().getHeroes()) {
            if (item.canEquip(h) && h.getItems().size() < h.getNumberItemSlots()) {
                h.addItem(item, h.getItems().size());
                ctx.getParty().removeItem(item);
                h.getBlankState();
                return;
            }
        }
    }

    private static void ensureOverlayOnTop() {
        if (Main.stage == null) return;
        for (Actor a : Main.stage.getActors()) {
            if (a instanceof LiveOverlayActor) {
                a.toFront();
                return;
            }
        }
        LiveOverlayActor overlay = new LiveOverlayActor();
        Main.stage.addActor(overlay);
        overlay.toFront();
    }

    private static void runOnRenderAndWait(Runnable r) throws Exception {
        CountDownLatch latch = new CountDownLatch(1);
        AtomicReference<Throwable> err = new AtomicReference<>();
        Gdx.app.postRunnable(() -> {
            try {
                r.run();
            } catch (Throwable t) {
                err.set(t);
            } finally {
                latch.countDown();
            }
        });
        latch.await();
        if (err.get() != null) {
            throw new RuntimeException(err.get());
        }
    }

    private static String buildHelloJson() {
        EffType[] ets = EffType.values();
        StringBuilder eb = new StringBuilder();
        eb.append('[');
        for (int i = 0; i < ets.length; i++) {
            if (i > 0) eb.append(',');
            eb.append(jsonStr(ets[i].name()));
        }
        eb.append(']');
        return "{\"ok\":true"
                + ",\"num_eff_types\":" + ets.length
                + ",\"num_keywords\":" + Keyword.values().length
                + ",\"num_hero_cols\":" + HeroCol.values().length
                + ",\"num_ent_sizes\":" + EntSize.values().length
                + ",\"eff_names\":" + eb
                + "}";
    }

    private static String buildObsJson() throws Exception {
        AtomicReference<String> ref = new AtomicReference<>("{}");
        runOnRenderAndWait(() -> ref.set(buildObsJsonOnRenderThread()));
        return ref.get();
    }

    private static String buildObsJsonOnRenderThread() {
        Phase p = PhaseManager.get().getPhase();
        boolean done = (p instanceof RunEndPhase);
        DungeonScreen ds = DungeonScreen.get();
        if (ds == null || ds.getFightLog() == null) {
            return "{\"phase\":\"TARGETING\",\"done\":true,\"victory\":false,\"level\":0,\"total_levels\":20,\"is_boss\":0,\"turn\":0,\"rerolls\":0,\"mana\":0,\"max_mana\":0,\"modifiers\":[],\"heroes\":[],\"monsters\":[],\"abilities\":[],\"options\":[],\"actions\":[]}";
        }

        FightLog fl = ds.getFightLog();
        Snapshot present = fl.getSnapshot(FightLog.Temporality.Present);
        Snapshot future = fl.getSnapshot(FightLog.Temporality.Future);
        DungeonContext ctx = liveCtx;

        String phaseName = "TARGETING";
        if (p instanceof PlayerRollingPhase) phaseName = "ROLLING";
        else if (p instanceof ChoicePhase) {
            List<Choosable> opts = ((ChoicePhase) p).getOptions();
            phaseName = (opts != null && !opts.isEmpty() && opts.get(0) instanceof Item) ? "LEVEL_END_ITEM" : "LEVEL_END_HERO";
        }

        StringBuilder sb = new StringBuilder(4096);
        sb.append("{\"phase\":\"").append(phaseName).append('"');
        sb.append(",\"done\":").append(done ? "true" : "false");
        sb.append(",\"victory\":").append(done && ctx != null && ctx.getCurrentLevelNumber() >= ctx.getTotalLength() ? "true" : "false");
        sb.append(",\"level\":").append(ctx != null ? ctx.getCurrentLevelNumber() : 1);
        sb.append(",\"total_levels\":").append(ctx != null ? ctx.getTotalLength() : 20);
        sb.append(",\"is_boss\":").append(ctx != null && ctx.isBossFight() ? 1 : 0);
        sb.append(",\"turn\":").append(present != null ? present.getTurn() : 0);
        int rerolls = (p instanceof PlayerRollingPhase) ? 1 : 0;
        sb.append(",\"rerolls\":").append(rerolls);
        sb.append(",\"mana\":").append(present != null ? present.getTotalMana() : 0);
        sb.append(",\"max_mana\":").append(present != null ? present.getMaxMana() : 0);

        sb.append(",\"modifiers\":[");
        if (ctx != null) {
            List<Modifier> mods = ctx.getCurrentModifiers();
            for (int i = 0; i < mods.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append(Math.floorMod(mods.get(i).getName().hashCode(), 512));
            }
        }
        sb.append(']');

        List<Ent> heroEnts = new ArrayList<>();
        sb.append(",\"heroes\":[");
        if (present != null) {
            List<EntState> hStates = present.getStates(true, null);
            for (int i = 0; i < hStates.size(); i++) {
                if (i > 0) sb.append(',');
                EntState hs = hStates.get(i);
                Hero h = (Hero) hs.getEnt();
                heroEnts.add(h);
                EntState fhs = future != null ? future.getState(h) : null;
                appendHeroJson(sb, h, hs, fhs);
            }
        }
        sb.append(']');

        List<Ent> monsterEnts = new ArrayList<>();
        sb.append(",\"monsters\":[");
        if (present != null) {
            List<EntState> mStates = present.getStates(false, null);
            for (int i = 0; i < mStates.size(); i++) {
                if (i > 0) sb.append(',');
                EntState ms = mStates.get(i);
                monsterEnts.add(ms.getEnt());
                appendMonsterJson(sb, ms, present, heroEnts);
            }
        }
        sb.append(']');

        List<Ability> abilityList = new ArrayList<>();
        sb.append(",\"abilities\":[");
        if (present != null && ("ROLLING".equals(phaseName) || "TARGETING".equals(phaseName))) {
            List<TP<Ability, Boolean>> abilities = SpellUtils.getAvailableSpells(present);
            int aIdx = 0;
            for (TP<Ability, Boolean> tp : abilities) {
                Ability ab = tp.a;
                if (!present.isAbilityAvailable(ab)) continue;
                boolean isTactic = ab instanceof Tactic;
                boolean canCast = ab.isUsable(present);
                if (ab instanceof Spell) {
                    Spell sp = (Spell) ab;
                    canCast = canCast && sp.canCast(present) && present.getTotalMana() >= present.getAbilityCost(sp);
                }
                if (aIdx > 0) sb.append(',');
                aIdx++;
                abilityList.add(ab);
                Eff eff = ab.getDerivedEffects(present);
                sb.append("{\"cost\":").append(isTactic ? 0 : present.getAbilityCost(ab));
                sb.append(",\"can_cast\":").append(canCast ? 1 : 0);
                sb.append(",\"is_tactic\":").append(isTactic ? 1 : 0);
                sb.append(",\"cost_heroes\":[");
                if (isTactic && canCast) {
                    List<Integer> usedIdx = ((Tactic) ab).getUsedHeroIndices(present);
                    if (usedIdx != null) {
                        for (int ci = 0; ci < usedIdx.size(); ci++) {
                            if (ci > 0) sb.append(',');
                            sb.append(usedIdx.get(ci));
                        }
                    }
                }
                sb.append("],\"eff\":");
                appendEffJson(sb, eff);
                sb.append('}');
            }
        }
        sb.append(']');

        sb.append(",\"options\":[");
        if (p instanceof ChoicePhase) {
            List<Choosable> opts = ((ChoicePhase) p).getOptions();
            if (opts != null) {
                for (int i = 0; i < opts.size(); i++) {
                    if (i > 0) sb.append(',');
                    Choosable c = opts.get(i);
                    int optType = (c instanceof HeroType) ? 0 : (c instanceof Item) ? 1 : (c instanceof Modifier) ? 2 : 3;
                    int col = (c instanceof HeroType) ? ((HeroType) c).heroCol.ordinal() : -1;
                    sb.append("{\"type\":").append(optType)
                            .append(",\"tier\":").append(c.getTier())
                            .append(",\"col\":").append(col)
                            .append(",\"hero_idx\":-1,\"slot_idx\":").append(c.isPositive() ? 1 : 0)
                            .append(",\"prior\":0.0}");
                }
            }
        }
        sb.append(']');

        cachedLegalActions.clear();
        sb.append(",\"actions\":[");
        if ("TARGETING".equals(phaseName) && present != null) {
            for (EntState hs : present.getStates(true, false)) {
                Hero h = (Hero) hs.getEnt();
                DieTargetable dt = h.getDie().getTargetable();
                if (dt == null || !dt.isUsable(present)) continue;
                Eff eff = dt.getDerivedEffects(present);
                if (eff.getType() == EffType.空白) continue;
                if (!eff.needsTarget()) {
                    cachedLegalActions.add(new LegalAction(0, dt, null));
                } else {
                    for (Ent tgt : TargetingManager.getValidTargets(present, dt, true)) {
                        cachedLegalActions.add(new LegalAction(0, dt, tgt));
                    }
                }
            }
            for (Ability ab : abilityList) {
                if (!ab.isUsable(present)) continue;
                if (ab instanceof Spell && (!((Spell) ab).canCast(present) || present.getTotalMana() < present.getAbilityCost(ab))) continue;
                Eff eff = ab.getDerivedEffects(present);
                if (!eff.needsTarget()) {
                    cachedLegalActions.add(new LegalAction(1, ab, null));
                } else {
                    for (Ent tgt : TargetingManager.getValidTargets(present, ab, true)) {
                        cachedLegalActions.add(new LegalAction(1, ab, tgt));
                    }
                }
            }
            cachedLegalActions.add(new LegalAction(2, null, null));

            for (int i = 0; i < cachedLegalActions.size(); i++) {
                if (i > 0) sb.append(',');
                LegalAction la = cachedLegalActions.get(i);
                int srcType = (la.kind == 0) ? 1 : (la.kind == 1) ? 2 : 0;
                int srcIdx = 0;
                if (la.kind == 0) srcIdx = heroEnts.indexOf(la.targetable.getSource());
                else if (la.kind == 1) srcIdx = abilityList.indexOf((Ability) la.targetable);
                int tgtType = 0;
                int tgtIdx = -1;
                if (la.target != null) {
                    int hi = heroEnts.indexOf(la.target);
                    if (hi >= 0) { tgtType = 1; tgtIdx = hi; }
                    else {
                        int mi = monsterEnts.indexOf(la.target);
                        if (mi >= 0) { tgtType = 2; tgtIdx = mi; }
                    }
                }
                sb.append("{\"kind\":").append(la.kind)
                        .append(",\"src_type\":").append(srcType)
                        .append(",\"src_idx\":").append(Math.max(0, srcIdx))
                        .append(",\"tgt_type\":").append(tgtType)
                        .append(",\"tgt_idx\":").append(tgtIdx)
                        .append('}');
            }
        } else if (p instanceof ChoicePhase) {
            List<Choosable> opts = ((ChoicePhase) p).getOptions();
            int nOpts = opts != null ? opts.size() : 0;
            for (int i = 0; i < nOpts; i++) {
                if (i > 0) sb.append(',');
                sb.append("{\"kind\":3,\"src_type\":3,\"src_idx\":").append(i).append(",\"tgt_type\":0,\"tgt_idx\":-1}");
            }
        }
        sb.append(']');

        sb.append('}');
        return sb.toString();
    }

    private static void appendHeroJson(StringBuilder sb, Hero h, EntState hs, EntState fhs) {
        sb.append("{\"hp\":").append(hs.getHp());
        sb.append(",\"max_hp\":").append(hs.getMaxHp());
        sb.append(",\"shields\":").append(hs.getShields());
        sb.append(",\"poison\":").append(hs.getPoisonDamageTaken());
        sb.append(",\"incoming\":").append(hs.getIncomingDamage());
        sb.append(",\"future_hp\":").append(fhs != null ? fhs.getHp() : hs.getHp());
        sb.append(",\"future_dead\":").append(fhs != null && fhs.isDead() ? 1 : 0);
        sb.append(",\"in_buffs\":").append(fhs != null && fhs.hasIncomingBuffs() ? 1 : 0);
        sb.append(",\"buffs\":").append(hs.numBuffs());
        sb.append(",\"col\":").append(h.getHeroType().heroCol.ordinal());
        sb.append(",\"size\":").append(h.getSize().ordinal());
        sb.append(",\"tier\":").append(h.getHeroType().getTier());
        sb.append(",\"dead\":").append(hs.isDead() ? 1 : 0);
        sb.append(",\"used\":").append(hs.isUsed() ? 1 : 0);
        sb.append(",\"locked\":").append(h.getDie().getState() == Die.DieState.Locked ? 1 : 0);
        sb.append(",\"up_idx\":").append(h.getDie().getSideIndex());
        sb.append(",\"sides\":[");
        List<EntSideState> sides = hs.getAllSideStates();
        for (int i = 0; i < sides.size(); i++) {
            if (i > 0) sb.append(',');
            appendEffJson(sb, sides.get(i).getCalculatedEffect());
        }
        sb.append("],\"traits\":[");
        List<Personal> personals = hs.getActivePersonals();
        for (int i = 0; i < personals.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(Math.floorMod(personals.get(i).getClass().getSimpleName().hashCode(), 512));
        }
        sb.append("]}");
    }

    private static void appendMonsterJson(StringBuilder sb, EntState ms, Snapshot present, List<Ent> heroEnts) {
        Ent m = ms.getEnt();
        sb.append("{\"hp\":").append(ms.getHp());
        sb.append(",\"max_hp\":").append(ms.getMaxHp());
        sb.append(",\"shields\":").append(ms.getShields());
        sb.append(",\"poison\":").append(ms.getPoisonDamageTaken());
        sb.append(",\"size\":").append(m.getSize().ordinal());
        sb.append(",\"dead\":").append((ms.isDead() || ms.isFled()) ? 1 : 0);
        sb.append(",\"imm_phys\":").append(ms.immuneToDamage(false) ? 1 : 0);
        sb.append(",\"imm_spell\":").append(ms.immuneToDamage(true) ? 1 : 0);
        sb.append(",\"trig_pip\":").append(ms.getMinTriggerPipHp());
        int upIdx = m.getDie().getSideIndex();
        List<EntSideState> sides = ms.getAllSideStates();
        Eff upEff = (upIdx >= 0 && upIdx < sides.size()) ? sides.get(upIdx).getCalculatedEffect() : null;
        sb.append(",\"up_eff\":");
        appendEffJson(sb, upEff);
        int tgtHeroIdx = -1;
        for (int i = 0; i < heroEnts.size(); i++) {
            List<Ent> targeters = present.getAllTargeters(heroEnts.get(i), true);
            if (targeters != null && targeters.contains(m)) { tgtHeroIdx = i; break; }
        }
        sb.append(",\"tgt_hero\":").append(tgtHeroIdx);
        sb.append(",\"traits\":[");
        List<Personal> personals = ms.getActivePersonals();
        for (int i = 0; i < personals.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(Math.floorMod(personals.get(i).getClass().getSimpleName().hashCode(), 512));
        }
        sb.append("]}");
    }

    private static void appendEffJson(StringBuilder sb, Eff eff) {
        if (eff == null) { sb.append("{\"t\":0,\"v\":0,\"kw\":[]}"); return; }
        EffType et = eff.getType();
        int val = (et == EffType.空白 || eff.getValue() == -999) ? 0 : eff.getValue();
        sb.append("{\"t\":").append(et.ordinal()).append(",\"v\":").append(val).append(",\"kw\":[");
        List<Keyword> kws = eff.getKeywords();
        for (int i = 0; i < kws.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(kws.get(i).ordinal());
        }
        sb.append("]}");
    }

    private static String jsonStr(String s) {
        if (s == null) return "\"\"";
        StringBuilder out = new StringBuilder(s.length() + 4);
        out.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '"') out.append("\\\"");
            else if (c == '\\') out.append("\\\\");
            else if (c == '\n') out.append("\\n");
            else out.append(c);
        }
        out.append('"');
        return out.toString();
    }

    private static String extractString(String json, String key, String def) {
        String pat = "\"" + key + "\":\"";
        int idx = json.indexOf(pat);
        if (idx < 0) return def;
        int start = idx + pat.length();
        int end = json.indexOf('"', start);
        return end > start ? json.substring(start, end) : def;
    }

    private static int extractInt(String json, String key, int def) {
        String pat = "\"" + key + "\":";
        int idx = json.indexOf(pat);
        if (idx < 0) return def;
        int start = idx + pat.length();
        int end = start;
        while (end < json.length() && (Character.isDigit(json.charAt(end)) || json.charAt(end) == '-')) end++;
        try { return Integer.parseInt(json.substring(start, end)); } catch (Exception e) { return def; }
    }

    private static float extractFloat(String json, String key, float def) {
        String pat = "\"" + key + "\":";
        int idx = json.indexOf(pat);
        if (idx < 0) return def;
        int start = idx + pat.length();
        int end = start;
        while (end < json.length() && (Character.isDigit(json.charAt(end)) || json.charAt(end) == '-' || json.charAt(end) == '.')) end++;
        try { return Float.parseFloat(json.substring(start, end)); } catch (Exception e) { return def; }
    }

    private static boolean[] extractBoolArray(String json, String key, int maxLen) {
        boolean[] res = new boolean[maxLen];
        String pat = "\"" + key + "\":[";
        int idx = json.indexOf(pat);
        if (idx < 0) return res;
        int start = idx + pat.length();
        int end = json.indexOf(']', start);
        if (end < 0) return res;
        String[] parts = json.substring(start, end).split(",");
        for (int i = 0; i < Math.min(parts.length, maxLen); i++) {
            String p = parts[i].trim();
            res[i] = "1".equals(p) || "true".equalsIgnoreCase(p);
        }
        return res;
    }
}
