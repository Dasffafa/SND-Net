import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.files.FileHandle;
import com.badlogic.gdx.Input;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3Application;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3ApplicationConfiguration;
import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.graphics.GL20;
import com.badlogic.gdx.math.Vector2;
import com.badlogic.gdx.graphics.g2d.Batch;
import com.badlogic.gdx.graphics.g2d.BitmapFont;
import com.badlogic.gdx.graphics.g2d.freetype.FreeTypeFontGenerator;
import com.badlogic.gdx.graphics.glutils.ShapeRenderer;
import com.badlogic.gdx.scenes.scene2d.Actor;
import com.badlogic.gdx.scenes.scene2d.Touchable;
import com.tann.dice.screens.dungeon.panels.EntContainer;
import com.tann.dice.screens.dungeon.panels.entPanel.EntPanelCombat;
import com.tann.dice.screens.dungeon.panels.entPanel.ItemHeroPanel;
import com.tann.dice.screens.generalPanels.PartyManagementPanel;
import com.tann.dice.gameplay.content.ent.group.Party;
import com.tann.dice.Main;
import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.EntSize;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.Monster;
import com.tann.dice.gameplay.content.ent.die.Die;
import com.tann.dice.gameplay.content.ent.die.EntDie;
import com.tann.dice.gameplay.content.ent.die.side.EntSide;
import com.tann.dice.gameplay.content.ent.type.EntType;
import com.tann.dice.gameplay.content.ent.type.HeroCol;
import com.tann.dice.gameplay.content.ent.type.HeroType;
import com.tann.dice.gameplay.content.item.Item;
import com.tann.dice.gameplay.context.DungeonContext;
import com.tann.dice.gameplay.effect.eff.Eff;
import com.tann.dice.gameplay.effect.eff.EffType;
import com.tann.dice.gameplay.effect.eff.keyword.Keyword;
import com.tann.dice.gameplay.effect.targetable.DieTargetable;
import com.tann.dice.gameplay.effect.targetable.Targetable;
import com.tann.dice.gameplay.effect.targetable.ability.Ability;
import com.tann.dice.gameplay.effect.targetable.ability.spell.Spell;
import com.tann.dice.gameplay.effect.targetable.ability.spell.SpellUtils;
import com.tann.dice.gameplay.effect.targetable.ability.tactic.Tactic;
import com.tann.dice.gameplay.fightLog.EntSideState;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.FightLog;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.modifier.Modifier;
import com.tann.dice.gameplay.phase.Phase;
import com.tann.dice.gameplay.phase.PhaseManager;
import com.tann.dice.gameplay.phase.endPhase.runEnd.RunEndPhase;
import com.tann.dice.gameplay.phase.gameplay.DamagePhase;
import com.tann.dice.gameplay.phase.gameplay.EnemyRollingPhase;
import com.tann.dice.gameplay.phase.gameplay.PlayerRollingPhase;
import com.tann.dice.gameplay.phase.gameplay.TargetingPhase;
import com.tann.dice.gameplay.phase.levelEndPhase.LevelEndPhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.MessagePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.ChoicePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.Choosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.ChoosableType;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.special.AndChoosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.special.LevelupHeroChoosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.special.OrChoosable;
import com.tann.dice.gameplay.save.settings.option.OptionLib;
import com.tann.dice.gameplay.trigger.personal.Personal;
import com.tann.dice.platform.audio.DefaultSoundHandler;
import com.tann.dice.platform.control.desktop.ItchControl;
import com.tann.dice.screens.dungeon.DungeonScreen;
import com.tann.dice.screens.Screen;
import com.tann.dice.screens.dungeon.TargetingManager;
import com.tann.dice.util.FontWrapper;
import com.tann.dice.util.TannFont;
import com.tann.dice.util.tp.TP;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.PrintStream;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;

/**
 * 实机监听分析器（不接管任何操作，玩家自由游玩原版桌面窗口）。
 * 实时监听游戏内阶段/局面/骰面/选项变化，将与训练完全一致的原始 obs JSON
 * 与人类可读对照标签推送给 Python 端的 live_advisor.py 进行模型推理与全概率分析。
 * HUD 默认显示；F8 切换。锁骰提示画在骰子旁，首选目标显示连线。
 */
public class LiveAdvisorLauncher {

    private static volatile String hudStatus = "SND-Net Live Advisor (F8: toggle)";
    private static volatile String hudDetail = "Play normally; AI output is in terminal";
    private static volatile boolean showHud = false;
    private static volatile boolean autoPlay = false;
    private static volatile long lastAutoActionMs = 0L;
    private static volatile int lastAutoEquipLevel = -1;
    private static volatile String hudGuide = "{}";
    private static volatile PartyManagementPanel activeEquipmentPanel;
    private static BitmapFont hudFont;
    private static BitmapFont gameFont;
    private static FreeTypeFontGenerator hudFontGenerator;
    private static FreeTypeFontGenerator gameFontGenerator;
    private static FontWrapper fusionWrapper;

    private static final Field AND_HAVE_ALL_FIELD;
    private static final Field CHOICE_ACTOR_MAP_FIELD;
        static {
        Field f = null;
        try {
            f = AndChoosable.class.getDeclaredField("haveAll");
            f.setAccessible(true);
        } catch (Exception ignored) {
            f = null;
        }
        AND_HAVE_ALL_FIELD = f;
        Field mapField = null;
        try {
            mapField = ChoicePhase.class.getDeclaredField("choiceActorMap");
            mapField.setAccessible(true);
        } catch (Exception ignored) {
            mapField = null;
        }
        CHOICE_ACTOR_MAP_FIELD = mapField;
    }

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

    /** 顶层只读 HUD（Touchable.disabled，绝不拦截玩家鼠标点击） */
    private static class AdvisorHudActor extends Actor {
        private ShapeRenderer sr;
        private static final List<GuideLabel> guideLabels = new ArrayList<>();

        AdvisorHudActor() {
            setTouchable(Touchable.disabled);
        }

        @Override
        public void draw(Batch batch, float parentAlpha) {
            if (getStage() == null) return;
            if (Gdx.input.isKeyJustPressed(Input.Keys.F8)) {
                showHud = !showHud;
            }
            if (Gdx.input.isKeyJustPressed(Input.Keys.F9)) {
                autoPlay = !autoPlay;
            }
            if (!showHud) {
                guideLabels.clear();
                return;
            }
            ensureFusionFonts();
            float sw = getStage().getWidth();
            float sh = getStage().getHeight();
            if (sr == null) sr = new ShapeRenderer();
            batch.end();
            Gdx.gl.glEnable(GL20.GL_BLEND);
            sr.setProjectionMatrix(getStage().getCamera().combined);
            sr.begin(ShapeRenderer.ShapeType.Filled);
            sr.setColor(0.05f, 0.06f, 0.10f, 0.72f);
            sr.rect(0, sh - 28f, sw, 28f);
            sr.end();
            guideLabels.clear();
            sr.begin(ShapeRenderer.ShapeType.Line);
            drawInGameGuides(sr);
            sr.end();
            Gdx.gl.glDisable(GL20.GL_BLEND);
            batch.begin();
            drawGuideLabels(batch);

            batch.setColor(Color.GOLD);
            LiveAdvisorLauncher.hudFont.draw(batch, hudStatus, 6f, sh - 1f);
            String autoTag = autoPlay ? "[AI接管: ON (F9)]" : "[AI接管: OFF (F9)]";
            batch.setColor(autoPlay ? Color.LIME : Color.LIGHT_GRAY);
            LiveAdvisorLauncher.hudFont.draw(batch, autoTag, Math.max(6f, sw - 125f), sh - 1f);
            batch.setColor(Color.WHITE);
            LiveAdvisorLauncher.hudFont.draw(batch, hudDetail, 6f, sh - 13f);
        }
    }

    public static void main(String[] args) {
        PrintStream ipcOut = System.out;
        System.setOut(System.err);

        Thread pollThread = new Thread(() -> runAdvisorLoop(ipcOut), "SND-LiveAdvisor-Poll");
        pollThread.setDaemon(true);
        pollThread.start();

        Thread stdinThread = new Thread(LiveAdvisorLauncher::runStdinLoop, "SND-LiveAdvisor-Stdin");
        stdinThread.setDaemon(true);
        stdinThread.start();

        Lwjgl3ApplicationConfiguration cfg = new Lwjgl3ApplicationConfiguration();
        cfg.setForegroundFPS(60);
        cfg.setIdleFPS(60);
        cfg.setWindowedMode(1280, 760);
        cfg.setBackBufferConfig(8, 8, 8, 8, 16, 0, 16);
        cfg.setTitle("Slice & Dice - SND-Net 实机监听分析模式");
        new Lwjgl3Application(new Main(new DefaultSoundHandler(), new ItchControl(), false), cfg);
    }

    @SuppressWarnings("unchecked")
    private static void ensureFusionFonts() {
        if (hudFontGenerator == null) {
            String fontPath = System.getenv("SND_HUD_TTF");
            if (fontPath == null || fontPath.isEmpty()) {
                throw new IllegalStateException("SND_HUD_TTF must point to the Fusion Pixel TTF font");
            }
            FileHandle fontFile = Gdx.files.absolute(fontPath);
            if (!fontFile.exists()) {
                throw new IllegalStateException("HUD TTF font not found: " + fontPath);
            }
            hudFontGenerator = new FreeTypeFontGenerator(fontFile);
        }
        if (hudFont == null) {
            FreeTypeFontGenerator.FreeTypeFontParameter hudParams = new FreeTypeFontGenerator.FreeTypeFontParameter();
            hudParams.size = 10;
            hudParams.mono = true;
            hudParams.incremental = true;
            hudParams.characters = FreeTypeFontGenerator.DEFAULT_CHARS
                    + "中文建议概率锁定骰子重掷首选动作目标胜利失败返回合成毒雾贷款跳过调整项英雄怪物生命法术选择装备层级道具回合治疗伤害护盾强度保持取消攻击能力增益消耗不选推荐当前状态停骰继续预测关第余已锁重抛集中百分比面阶段施放使用敌人友方阵亡效果层数造成死亡成功结束未来物理魔法免疫目标法术战术升级携带组合剩余当前轮次着色"
                    + "、，。！？：；（）【】《》+-=|/#.%0123456789<>_ ";
            hudFont = hudFontGenerator.generateFont(hudParams);
            hudFont.setUseIntegerPositions(true);
        }
        if (Main.stage == null || TannFont.font == null) {
            return;
        }
        try {
            if (fusionWrapper == null) {
                String fontPath = System.getenv("SND_HUD_TTF");
                if (fontPath != null && !fontPath.isEmpty()) {
                    FileHandle fontFile = Gdx.files.absolute(fontPath);
                    if (fontFile.exists()) {
                        if (gameFontGenerator == null) {
                            gameFontGenerator = new FreeTypeFontGenerator(fontFile);
                        }
                        FreeTypeFontGenerator.FreeTypeFontParameter gameParams = new FreeTypeFontGenerator.FreeTypeFontParameter();
                        gameParams.size = 10;
                        gameParams.mono = false;
                        gameParams.incremental = true;
                        gameParams.characters = FreeTypeFontGenerator.DEFAULT_CHARS;
                        gameFont = gameFontGenerator.generateFont(gameParams);

                        Method fromBitmapFonts = FontWrapper.class.getDeclaredMethod(
                                "fromBitmapFonts", float.class, BitmapFont.class, BitmapFont.class, BitmapFont.class);
                        fromBitmapFonts.setAccessible(true);
                        fusionWrapper = (FontWrapper) fromBitmapFonts.invoke(null, 0.66f, gameFont, gameFont, gameFont);
                    }
                }
            }
            if (fusionWrapper != null && OptionLib.FONT != null && FontWrapper.getFont() != fusionWrapper) {
                Field loadedFontsField = FontWrapper.class.getDeclaredField("LOADED_FONTS");
                loadedFontsField.setAccessible(true);
                Map<Integer, FontWrapper> loadedFonts = (Map<Integer, FontWrapper>) loadedFontsField.get(null);
                loadedFonts.put(5, fusionWrapper);
                Field tannFontField = FontWrapper.class.getDeclaredField("TANN_FONT");
                tannFontField.setAccessible(true);
                tannFontField.set(null, fusionWrapper);
                OptionLib.FONT.setValue(5, false);
            }
        } catch (Throwable t) {
            System.err.println("[LiveAdvisorLauncher] Failed to install in-game Fusion Pixel font: " + t.getMessage());
        }
    }

    private static void executeAutoActionOnRenderThread(String cmdJson) {
        if (!autoPlay) return;
        long now = System.currentTimeMillis();

        DungeonScreen ds = DungeonScreen.get();
        if (ds == null) return;
        Phase p = PhaseManager.get().getPhase();
        if (p instanceof DamagePhase || p instanceof EnemyRollingPhase || p instanceof RunEndPhase) return;
        if (ds.rollManager != null && !ds.rollManager.allDiceStopped()) return;
        FightLog fl = ds.getFightLog();
        if (fl == null) return;
        Snapshot present = fl.getSnapshot(FightLog.Temporality.Present);
        if (present == null) return;

        String phase = extractString(cmdJson, "phase", "");
        try {
            if ("ROLLING".equals(phase) && p instanceof PlayerRollingPhase) {
                DungeonContext ctx = ds.getDungeonContext();
                if (ctx != null && ctx.getParty() != null && present.getTurn() == 1) {
                    int curLvl = ctx.getCurrentLevelNumber();
                    if (curLvl != lastAutoEquipLevel) {
                        Party party = ctx.getParty();
                        List<Item> bag = party.getItems(false);
                        boolean canEquipAny = false;
                        if (!bag.isEmpty()) {
                            for (Hero h : party.getHeroes()) {
                                if (h.getItems().size() >= h.getNumberItemSlots()) continue;
                                for (Item it : bag) {
                                    if (it.canEquip(h)) {
                                        canEquipAny = true;
                                        break;
                                    }
                                }
                                if (canEquipAny) break;
                            }
                        }
                        lastAutoEquipLevel = curLvl;
                        if (canEquipAny) {
                            lastAutoActionMs = now;
                            ds.toggleHiddenInventory(true);
                            return;
                        }
                    }
                }
                int stop = extractInt(cmdJson, "stop", 1);
                if (stop == 1 || present.getRolls() <= 0) {
                    lastAutoActionMs = now;
                    ds.confirmClicked(true);
                    return;
                }
                List<String> locks = parseIntArray(extractArray(cmdJson, "locks"));
                if (ds.hero != null) {
                    List<Ent> ents = ds.hero.getEntities();
                    for (int i = 0; i < Math.min(locks.size(), ents.size()); i++) {
                        int wantLock = Integer.parseInt(locks.get(i));
                        if (wantLock < 0 || !(ents.get(i) instanceof Hero)) continue;
                        EntDie die = ((Hero) ents.get(i)).getDie();
                        if (die == null) continue;
                        boolean isLocked = die.getState().isLockedOrLocking();
                        if ((wantLock == 1) != isLocked) {
                            die.toggleLock();
                        }
                    }
                }
                if (ds.rollManager != null) {
                    lastAutoActionMs = now;
                    if (!ds.rollManager.requestPlayerRoll()) {
                        ds.rollManager.requestPlayerRoll();
                    }
                }
            } else if ("TARGETING".equals(phase) && p instanceof TargetingPhase) {
                int kind = extractInt(cmdJson, "kind", -1);
                if (kind == 2) {
                    lastAutoActionMs = now;
                    ds.confirmClicked(true);
                    return;
                }
                int srcType = extractInt(cmdJson, "src_type", 0);
                int srcIdx = extractInt(cmdJson, "src_idx", -1);
                int tgtType = extractInt(cmdJson, "tgt_type", 0);
                int tgtIdx = extractInt(cmdJson, "tgt_idx", -1);
                Targetable targetable = null;
                if (kind == 0 || srcType == 1) {
                    if (ds.hero != null && srcIdx >= 0 && srcIdx < ds.hero.getEntities().size()) {
                        Ent srcEnt = ds.hero.getEntities().get(srcIdx);
                        if (srcEnt instanceof Hero) targetable = ((Hero) srcEnt).getDie().getTargetable();
                    }
                } else if (kind == 1 || srcType == 2) {
                    if (ds.abilityHolder != null && srcIdx >= 0) {
                        targetable = ds.abilityHolder.getByIndex(srcIdx);
                    }
                }
                if (targetable == null || ds.targetingManager == null) return;
                Ent tgtEnt = null;
                if (tgtType == 1 && ds.hero != null && tgtIdx >= 0 && tgtIdx < ds.hero.getEntities().size()) {
                    tgtEnt = ds.hero.getEntities().get(tgtIdx);
                } else if (tgtType == 2 && ds.enemy != null && tgtIdx >= 0 && tgtIdx < ds.enemy.getEntities().size()) {
                    tgtEnt = ds.enemy.getEntities().get(tgtIdx);
                }
                lastAutoActionMs = now;
                ds.targetingManager.target(tgtEnt, targetable);
            } else if ("EQUIP_PHASE".equals(phase)) {
                DungeonContext ctx = ds.getDungeonContext();
                if (ctx == null || ctx.getParty() == null) return;
                Party party = ctx.getParty();
                lastAutoEquipLevel = ctx.getCurrentLevelNumber();
                PartyManagementPanel panel = (ds.partyManagementPanel != null && ds.partyManagementPanel.getStage() != null)
                        ? ds.partyManagementPanel
                        : findPartyManagementPanel(stageRoot());
                int kind = extractInt(cmdJson, "kind", 6);
                if (kind == 5) {
                    int bagIdx = extractInt(cmdJson, "src_idx", -1);
                    int heroIdx = extractInt(cmdJson, "tgt_idx", -1);
                    List<Item> bag = party.getItems(false);
                    List<Hero> heroes = party.getHeroes();
                    if (bagIdx >= 0 && bagIdx < bag.size() && heroIdx >= 0 && heroIdx < heroes.size()) {
                        Item it = bag.get(bagIdx);
                        Hero h = heroes.get(heroIdx);
                        if (it.canEquip(h) && h.getItems().size() < h.getNumberItemSlots()) {
                            lastAutoActionMs = now;
                            if (panel != null) {
                                panel.equip(h, it, h.getItems().size());
                            } else {
                                h.addItem(it);
                                party.removeItem(it);
                                party.afterEquip();
                            }
                            return;
                        }
                    }
                }
                lastAutoActionMs = now;
                ds.toggleHiddenInventory(false);
                if (panel != null && panel.getStage() != null) {
                    panel.remove();
                }
                if (activeEquipmentPanel != null && activeEquipmentPanel.getStage() != null) {
                    activeEquipmentPanel.remove();
                    activeEquipmentPanel = null;
                }
            } else if (p instanceof ChoicePhase) {
                ChoicePhase cp = (ChoicePhase) p;
                List<Choosable> opts = cp.getOptions();
                int optIdx = extractInt(cmdJson, "opt_idx", 0);
                if (opts != null && optIdx >= 0 && optIdx < opts.size()) {
                    lastAutoActionMs = now;
                    Method chooseMethod = ChoicePhase.class.getDeclaredMethod("choose", List.class, boolean.class);
                    chooseMethod.setAccessible(true);
                    chooseMethod.invoke(cp, java.util.Collections.singletonList(opts.get(optIdx)), true);
                    if (PhaseManager.get().getPhase() == cp) {
                        chooseMethod.invoke(cp, java.util.Collections.singletonList(opts.get(optIdx)), false);
                    }
                }
            }
        } catch (Throwable t) {
            System.err.println("[LiveAdvisorLauncher] auto-play action failed: " + t.getMessage());
        }
    }

    private static void runStdinLoop() {
        try {
            BufferedReader reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
            String line;
            while ((line = reader.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                String cmd = extractString(line, "cmd", "");
                if ("hud".equals(cmd)) {
                    hudStatus = extractString(line, "status", hudStatus);
                    hudDetail = extractString(line, "detail", hudDetail);
                    hudGuide = extractObject(line, "guide");
                } else if ("set_auto".equals(cmd)) {
                    autoPlay = extractInt(line, "enabled", 0) != 0;
                } else if ("act".equals(cmd)) {
                    if (autoPlay && Gdx.app != null) {
                        final String actJson = line;
                        Gdx.app.postRunnable(() -> executeAutoActionOnRenderThread(actJson));
                    }
                } else if ("quit".equals(cmd)) {
                    if (Gdx.app != null) {
                        Gdx.app.postRunnable(() -> Gdx.app.exit());
                    }
                    break;
                }
            }
        } catch (Exception ignored) {
        }
    }

    private static void runAdvisorLoop(PrintStream ipcOut) {
        try {
            while (true) {
                try {
                    if (Gdx.app != null && Main.self() != null && Main.atlas != null && Main.stage != null) {
                        break;
                    }
                } catch (Exception ignored) {
                }
                Thread.sleep(100);
            }

            runOnRenderAndWait(() -> {
                ensureHudOnTop();
            });

            BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(ipcOut, StandardCharsets.UTF_8));
            writer.write(buildHelloJson());
            writer.write('\n');
            writer.flush();

            String lastSignature = "";
            while (true) {
                AtomicReference<String> payloadRef = new AtomicReference<>(null);
                try {
                    runOnRenderAndWait(() -> {
                        ensureFusionFonts();
                        ensureHudOnTop();
                        payloadRef.set(captureStateOnRenderThread());
                    });
                } catch (Exception ignored) {
                }

                String payload = payloadRef.get();
                if (payload != null && !payload.equals(lastSignature)) {
                    lastSignature = payload;
                    writer.write(payload);
                    writer.write('\n');
                    writer.flush();
                }
                Thread.sleep(220);
            }
        } catch (Exception e) {
            System.err.println("[LiveAdvisorLauncher] error: " + e.getMessage());
            e.printStackTrace(System.err);
        }
    }









    private static void ensureHudOnTop() {
        if (Main.stage == null) return;
        for (Actor a : Main.stage.getActors()) {
            if (a instanceof AdvisorHudActor) {
                a.toFront();
                return;
            }
        }
        AdvisorHudActor hud = new AdvisorHudActor();
        Main.stage.addActor(hud);
        hud.toFront();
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
        return HeadlessGymServer.buildHelloJsonStatic(true);
    }

    private static String captureStateOnRenderThread() {
        DungeonScreen ds = DungeonScreen.get();
        if (ds == null) return null;
        Phase p = PhaseManager.get().getPhase();
        if (p == null) return null;

        // 动画过渡中不采样，等骰子停稳/特效播完再快照
        if (p instanceof DamagePhase || p instanceof EnemyRollingPhase) return null;
        if (ds.rollManager != null && !ds.rollManager.allDiceStopped()) return null;
        if (autoPlay && (p instanceof MessagePhase || p instanceof LevelEndPhase)) {
            long now = System.currentTimeMillis();
            if (now - lastAutoActionMs >= 320L) {
                lastAutoActionMs = now;
                p.keyPress(Input.Keys.ENTER);
            }
            return null;
        }
        FightLog fl = ds.getFightLog();
        if (fl == null) return null;
        if (fl.anyHidingVisual()) return null;

        boolean inEquipmentScreen = ds.partyManagementPanel != null && ds.partyManagementPanel.getStage() != null;
        boolean inInventoryScreen = hasVisibleInventoryPanel();
        boolean supported = (p instanceof PlayerRollingPhase)
                || (p instanceof TargetingPhase)
                || (p instanceof ChoicePhase)
                || (p instanceof RunEndPhase)
                || inEquipmentScreen
                || inInventoryScreen;
        if (!supported) {
            if (autoPlay) {
                hudDetail = "当前阶段暂需手动处理: " + p.getClass().getSimpleName();
            }
            return null;
        }

        Snapshot present = fl.getSnapshot(FightLog.Temporality.Present);
        Snapshot future = fl.getSnapshot(FightLog.Temporality.Future);
        DungeonContext ctx = ds.getDungeonContext();
        if (ctx == null) ctx = DungeonScreen.getCurrentContextIfInGame();

        boolean done = (p instanceof RunEndPhase);
        String phaseName = "TARGETING";
        if (p instanceof PlayerRollingPhase) {
            phaseName = "ROLLING";
        } else if (p instanceof ChoicePhase) {
            ChoicePhase choice = (ChoicePhase) p;
            List<Choosable> choices = choice.getOptions();
            boolean isHeroChoice = false;
            boolean allItem = true;
            if (choices != null && !choices.isEmpty()) {
                for (Choosable c : choices) {
                    if (c instanceof HeroType || c instanceof LevelupHeroChoosable) isHeroChoice = true;
                    if (!(c instanceof Item)) allItem = false;
                }
            } else {
                allItem = false;
            }
            phaseName = isHeroChoice ? "LEVEL_END_HERO" : (allItem ? "LEVEL_END_ITEM" : "LEVEL_END_EVENT");
        }

        if (inEquipmentScreen || inInventoryScreen) phaseName = "EQUIP_PHASE";
        StringBuilder obs = new StringBuilder(6144);
        StringBuilder lbl = new StringBuilder(4096);

        obs.append("{\"phase\":").append(jsonStr(phaseName));
        obs.append(",\"done\":").append(done ? "true" : "false");
        obs.append(",\"victory\":").append(done && ctx != null && ctx.getCurrentLevelNumber() >= ctx.getTotalLength() ? "true" : "false");
        obs.append(",\"level\":").append(ctx != null ? ctx.getCurrentLevelNumber() : 1);
        obs.append(",\"total_levels\":").append(ctx != null ? ctx.getTotalLength() : 20);
        obs.append(",\"is_boss\":").append(ctx != null && ctx.isBossFight() ? 1 : 0);
        obs.append(",\"turn\":").append(present != null ? present.getTurn() : 0);
        int rerolls = (p instanceof PlayerRollingPhase && present != null) ? present.getRolls() : 0;
        obs.append(",\"rerolls\":").append(rerolls);
        obs.append(",\"mana\":").append(present != null ? present.getTotalMana() : 0);
        obs.append(",\"max_mana\":").append(present != null ? present.getMaxMana() : 0);

        obs.append(",\"modifiers\":");
        lbl.append("{\"phase_class\":").append(jsonStr(p.getClass().getSimpleName()));
        lbl.append(",\"mod_names\":[");
        if (ctx != null) {
            List<Modifier> mods = ctx.getCurrentModifiers();
            HeadlessGymServer.appendModifiersJson(obs, mods);
            for (int i = 0; i < mods.size(); i++) {
                if (i > 0) lbl.append(',');
                String mn = mods.get(i).getName();
                lbl.append(jsonStr(stripTags(mn)));
            }
        } else {
            obs.append("[]");
        }
        lbl.append(']');

        // Global end-turn death summary
        HeadlessGymServer.appendGlobalEndTurnSummary(obs, present, future);

        // Heroes
        List<Ent> heroEnts = new ArrayList<>();
        obs.append(",\"heroes\":[");
        lbl.append(",\"hero_names\":[");
        List<String> heroUpDescs = new ArrayList<>();
        List<String> heroItemsSummary = new ArrayList<>();
        if (("EQUIP_PHASE".equals(phaseName) || phaseName.startsWith("LEVEL_END_")) && ctx != null && ctx.getParty() != null) {
            List<Hero> partyHeroes = ctx.getParty().getHeroes();
            for (int i = 0; i < partyHeroes.size(); i++) {
                if (i > 0) { obs.append(','); lbl.append(','); }
                Hero h = partyHeroes.get(i);
                heroEnts.add(h);
                EntState hs = new EntState(h, null, ctx.getModifierGlobalsIncludingLinked());
                HeadlessGymServer.appendHeroJson(obs, h, hs, hs, false, false,
                        Math.max(0, h.getNumberItemSlots() - h.getItems().size()), i, partyHeroes.size(), true);
                lbl.append(jsonStr(stripTags(h.getName(true))));
                heroUpDescs.add("");
                List<Item> equipped = h.getItems();
                StringBuilder names = new StringBuilder();
                if (equipped != null) {
                    for (int ei = 0; ei < equipped.size(); ei++) {
                        if (ei > 0) names.append('+');
                        names.append(stripTags(equipped.get(ei).getName()));
                    }
                }
                heroItemsSummary.add(names.toString());
            }
        } else if (present != null) {
            List<EntState> hStates = present.getStates(true, null);
            for (int i = 0; i < hStates.size(); i++) {
                if (i > 0) { obs.append(','); lbl.append(','); }
                EntState hs = hStates.get(i);
                Hero h = (Hero) hs.getEnt();
                heroEnts.add(h);
                EntState fhs = future != null ? future.getState(h) : null;
                int openSlots = Math.max(0, h.getNumberItemSlots() - h.getItems().size());
                HeadlessGymServer.appendHeroJson(obs, h, hs, fhs, hs.isUsed(), false, openSlots, i, hStates.size(), false);
                lbl.append(jsonStr(stripTags(h.getName(true))));
                int upIdx = h.getDie().getSideIndex();
                List<EntSideState> sides = hs.getAllSideStates();
                String upDesc = (upIdx >= 0 && upIdx < sides.size()) ? stripTags(sides.get(upIdx).describe()) : "";
                heroUpDescs.add(upDesc);
                List<Item> eqs = h.getItems();
                StringBuilder isb = new StringBuilder();
                if (eqs != null) {
                    for (int ei = 0; ei < eqs.size(); ei++) {
                        if (ei > 0) isb.append('+');
                        isb.append(stripTags(eqs.get(ei).getName()));
                    }
                }
                heroItemsSummary.add(isb.toString());
            }
        }
        obs.append(']');
        lbl.append(']');
        appendStringArray(lbl, "hero_up_descs", heroUpDescs);
        appendStringArray(lbl, "hero_items", heroItemsSummary);

        // Monsters
        List<Ent> monsterEnts = new ArrayList<>();
        obs.append(",\"monsters\":[");
        lbl.append(",\"monster_names\":[");
        List<String> monIntentDescs = new ArrayList<>();
        if (present != null && ("ROLLING".equals(phaseName) || "TARGETING".equals(phaseName))) {
            List<EntState> mStates = present.getStates(false, null);
            List<Monster> reinf = present.getReinforcements();
            int totalMons = mStates.size() + (reinf != null ? reinf.size() : 0);
            for (int i = 0; i < mStates.size(); i++) {
                if (i > 0) { obs.append(','); lbl.append(','); }
                EntState ms = mStates.get(i);
                monsterEnts.add(ms.getEnt());
                HeadlessGymServer.appendMonsterJson(obs, ms, present, future, heroEnts, i, totalMons);
                lbl.append(jsonStr(stripTags(ms.getEnt().getName(true))));
                int upIdx = ms.getEnt().getDie().getSideIndex();
                List<EntSideState> sides = ms.getAllSideStates();
                String mDesc = (!ms.isDead() && !ms.isFled() && upIdx >= 0 && upIdx < sides.size()) ? stripTags(sides.get(upIdx).describe()) : "";
                monIntentDescs.add(mDesc);
            }
            if (reinf != null) {
                for (int i = 0; i < reinf.size(); i++) {
                    if (!mStates.isEmpty() || i > 0) { obs.append(','); lbl.append(','); }
                    Monster rm = reinf.get(i);
                    EntState rms = new EntState(rm, null, ctx != null ? ctx.getModifierGlobalsIncludingLinked() : new ArrayList<>());
                    HeadlessGymServer.appendPreviewMonsterJson(obs, rms, true, mStates.size() + i, totalMons);
                    lbl.append(jsonStr("[增援] " + stripTags(rm.getName(true))));
                    monIntentDescs.add("增援待命");
                }
            }
        } else if (ctx != null && ctx.getCurrentLevel() != null) {
            List<com.tann.dice.gameplay.content.ent.type.MonsterType> previewTypes = ctx.getCurrentLevel().getMonsterList();
            if (previewTypes != null) {
                for (int i = 0; i < previewTypes.size(); i++) {
                    if (i > 0) { obs.append(','); lbl.append(','); }
                    Monster pm = previewTypes.get(i).makeEnt();
                    EntState pms = new EntState(pm, null, ctx.getModifierGlobalsIncludingLinked());
                    HeadlessGymServer.appendPreviewMonsterJson(obs, pms, false, i, previewTypes.size());
                    lbl.append(jsonStr(stripTags(pm.getName(true))));
                    monIntentDescs.add("下一战预告");
                }
            }
        }
        obs.append(']');
        lbl.append(']');
        appendStringArray(lbl, "monster_intents", monIntentDescs);

        // Abilities
        List<Ability> abilityList = new ArrayList<>();
        List<String> abNames = new ArrayList<>();
        List<String> abDescs = new ArrayList<>();
        obs.append(",\"abilities\":[");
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
                if (aIdx > 0) obs.append(',');
                aIdx++;
                abilityList.add(ab);
                Eff eff = ab.getDerivedEffects(present);
                abNames.add((isTactic ? "战术·" : "法术·") + stripTags(ab.getTitle()));
                abDescs.add(eff != null ? stripTags(eff.describe()).replace('\n', ' ') : "");
                obs.append("{\"cost\":").append(isTactic ? 0 : present.getAbilityCost(ab));
                obs.append(",\"can_cast\":").append(canCast ? 1 : 0);
                obs.append(",\"is_tactic\":").append(isTactic ? 1 : 0);
                obs.append(",\"cost_heroes\":[");
                if (isTactic && canCast) {
                    List<Integer> usedIdx = ((Tactic) ab).getUsedHeroIndices(present);
                    if (usedIdx != null) {
                        for (int ci = 0; ci < usedIdx.size(); ci++) {
                            if (ci > 0) obs.append(',');
                            obs.append(usedIdx.get(ci));
                        }
                    }
                }
                obs.append("],\"eff\":");
                HeadlessGymServer.appendEffJson(obs, eff);
                HeadlessGymServer.appendAbilityEffExtras(obs, eff);
                obs.append('}');
            }
        }
        obs.append(']');
        appendStringArray(lbl, "ability_names", abNames);
        appendStringArray(lbl, "ability_descs", abDescs);

        // Options (with full intrinsic option details matching HeadlessGymServer)
        List<String> optNames = new ArrayList<>();
        List<String> optDescs = new ArrayList<>();
        obs.append(",\"options\":[");
        if ("EQUIP_PHASE".equals(phaseName) && ctx != null && present != null) {
            appendEquipOptionJson(obs, ctx.getParty(), present, ctx);
        } else if (p instanceof ChoicePhase) {
            List<Choosable> opts = ((ChoicePhase) p).getOptions();
            List<Hero> partyHeroes = (ctx != null && ctx.getParty() != null) ? ctx.getParty().getHeroes() : new ArrayList<>();
            if (opts != null) {
                for (int i = 0; i < opts.size(); i++) {
                    if (i > 0) obs.append(',');
                    Choosable c = opts.get(i);
                    HeroType ht = (c instanceof HeroType) ? (HeroType) c
                            : (c instanceof LevelupHeroChoosable) ? ((LevelupHeroChoosable) c).getHeroType() : null;
                    int optType = (ht != null) ? 0
                            : (c instanceof Item) ? 1
                            : (c instanceof Modifier) ? 2 : 3;
                    int col = (ht != null && ht.heroCol != null) ? ht.heroCol.ordinal() : -1;
                    int heroIdx = -1;
                    if (ht != null && ctx != null && ctx.getParty() != null) {
                        Hero targetH = ctx.getParty().getHeroFor(ht, i);
                        if (targetH != null) heroIdx = partyHeroes.indexOf(targetH);
                    }
                    obs.append("{\"type\":").append(optType)
                            .append(",\"tier\":").append(c.getTier())
                            .append(",\"col\":").append(col)
                            .append(",\"hero_idx\":").append(heroIdx)
                            .append(",\"hero2_idx\":-1,\"slot_idx\":").append(c.isPositive() ? 1 : 0)
                            .append(",\"prior\":0.0");
                    HeadlessGymServer.appendOptionDetailJsonStatic(obs, c, ctx, present, null, 0);
                    obs.append('}');
                    optNames.add(stripTags(c.getName()));
                    String d = "";
                    try {
                        d = stripTags(c.describe()).replace('\n', ' ');
                    } catch (Exception ignored) {
                    }
                    optDescs.add(d);
                }
            }
        }
        obs.append(']');
        appendStringArray(lbl, "option_names", optNames);
        appendStringArray(lbl, "option_descs", optDescs);

        // Legal actions
        List<LegalAction> legalActions = new ArrayList<>();
        List<String> actionDescs = new ArrayList<>();
        obs.append(",\"actions\":[");
        if ("TARGETING".equals(phaseName) && present != null) {
            for (EntState hs : present.getStates(true, false)) {
                if (hs.isUsed()) continue;
                Hero h = (Hero) hs.getEnt();
                DieTargetable dt = h.getDie().getTargetable();
                if (dt == null || !dt.isUsable(present)) continue;
                Eff eff = dt.getDerivedEffects(present);
                if (eff.getType() == EffType.空白) continue;
                if (!eff.needsTarget()) {
                    legalActions.add(new LegalAction(0, dt, null));
                } else {
                    for (Ent tgt : new java.util.LinkedHashSet<>(TargetingManager.getValidTargets(present, dt, true))) {
                        legalActions.add(new LegalAction(0, dt, tgt));
                    }
                }
            }
            for (Ability ab : abilityList) {
                if (!ab.isUsable(present)) continue;
                if (ab instanceof Spell && (!((Spell) ab).canCast(present) || present.getTotalMana() < present.getAbilityCost(ab))) continue;
                Eff eff = ab.getDerivedEffects(present);
                if (!eff.needsTarget()) {
                    legalActions.add(new LegalAction(1, ab, null));
                } else {
                    for (Ent tgt : new java.util.LinkedHashSet<>(TargetingManager.getValidTargets(present, ab, true))) {
                        legalActions.add(new LegalAction(1, ab, tgt));
                    }
                }
            }
            legalActions.add(new LegalAction(2, null, null));

            for (int i = 0; i < legalActions.size(); i++) {
                if (i > 0) obs.append(',');
                LegalAction la = legalActions.get(i);
                int srcType = (la.kind == 0) ? 1 : (la.kind == 1) ? 2 : 0;
                int srcIdx = 0;
                if (la.kind == 0) srcIdx = heroEnts.indexOf(la.targetable.getSource());
                else if (la.kind == 1) srcIdx = abilityList.indexOf((Ability) la.targetable);
                int tgtType = 0;
                int tgtIdx = -1;
                String tgtDesc = "无目标";
                if (la.target != null) {
                    int hi = heroEnts.indexOf(la.target);
                    if (hi >= 0) {
                        tgtType = 1;
                        tgtIdx = hi;
                        tgtDesc = stripTags(la.target.getName(true)) + "(友#" + hi + ")";
                    } else {
                        int mi = monsterEnts.indexOf(la.target);
                        if (mi >= 0) {
                            tgtType = 2;
                            tgtIdx = mi;
                            tgtDesc = stripTags(la.target.getName(true)) + "(敌#" + mi + ")";
                        }
                    }
                }
                obs.append("{\"kind\":").append(la.kind)
                        .append(",\"src_type\":").append(srcType)
                        .append(",\"src_idx\":").append(Math.max(0, srcIdx))
                        .append(",\"tgt_type\":").append(tgtType)
                        .append(",\"tgt_idx\":").append(tgtIdx)
                        .append(",\"preview\":");
                HeadlessGymServer.appendActionPreviewJson(obs, present, future, la.kind, la.targetable, la.target, heroEnts, monsterEnts);
                obs.append('}');

                if (la.kind == 2) {
                    actionDescs.add("结束回合");
                } else if (la.kind == 0) {
                    String hName = (srcIdx >= 0 && srcIdx < heroEnts.size()) ? stripTags(heroEnts.get(srcIdx).getName(true)) : "Hero";
                    String sDesc = (srcIdx >= 0 && srcIdx < heroUpDescs.size()) ? heroUpDescs.get(srcIdx) : "";
                    actionDescs.add(hName + ": " + sDesc + " -> " + tgtDesc);
                } else {
                    String aName = (srcIdx >= 0 && srcIdx < abNames.size()) ? abNames.get(srcIdx) : "Ability";
                    String aDesc = (srcIdx >= 0 && srcIdx < abDescs.size()) ? abDescs.get(srcIdx) : "";
                    actionDescs.add(aName + "(" + aDesc + ") -> " + tgtDesc);
                }
            }
        } else if ("EQUIP_PHASE".equals(phaseName) && ctx != null && present != null) {
            appendEquipActions(obs, lbl, ctx.getParty());
        } else if (p instanceof ChoicePhase) {
            List<Choosable> opts = ((ChoicePhase) p).getOptions();
            int nOpts = opts != null ? opts.size() : 0;
            for (int i = 0; i < nOpts; i++) {
                if (i > 0) obs.append(',');
                obs.append("{\"kind\":3,\"src_type\":3,\"src_idx\":").append(i).append(",\"tgt_type\":0,\"tgt_idx\":-1}");
                String on = i < optNames.size() ? optNames.get(i) : ("选项" + i);
                String od = i < optDescs.size() ? optDescs.get(i) : "";
                actionDescs.add("选择 [" + i + "] " + on + (od.isEmpty() ? "" : (" (" + od + ")")));
            }
        }
        obs.append(']');
        obs.append('}');

        appendStringArray(lbl, "action_descs", actionDescs);
        lbl.append('}');

        return "{\"event\":\"state\",\"obs\":" + obs + ",\"labels\":" + lbl + "}";
    }

    private static void appendEquipOptionJson(StringBuilder obs, Party party, Snapshot present, DungeonContext ctx) {
        List<Item> bag = party.getItems(false);
        for (int i = 0; i < bag.size(); i++) {
            if (i > 0) obs.append(',');
            Item item = bag.get(i);
            obs.append("{\"type\":5,\"tier\":").append(item.getTier())
                    .append(",\"col\":-1,\"hero_idx\":-1,\"hero2_idx\":-1,\"slot_idx\":0,\"prior\":0.0");
            HeadlessGymServer.appendOptionDetailJsonStatic(obs, item, ctx, present, null, 0);
            obs.append('}');
        }
    }

    private static void appendEquipActions(StringBuilder obs, StringBuilder lbl, Party party) {
        List<Hero> heroes = party.getHeroes();
        List<Item> bag = party.getItems(false);
        List<String> descs = new ArrayList<>();
        boolean first = true;
        for (int bi = 0; bi < bag.size(); bi++) {
            Item item = bag.get(bi);
            for (int hi = 0; hi < heroes.size(); hi++) {
                Hero hero = heroes.get(hi);
                if (!item.canEquip(hero) || hero.getItems().size() >= hero.getNumberItemSlots()) continue;
                if (!first) obs.append(',');
                first = false;
                obs.append("{\"kind\":5,\"src_type\":3,\"src_idx\":").append(bi)
                        .append(",\"tgt_type\":1,\"tgt_idx\":").append(hi).append('}');
                descs.add("装上 " + stripTags(item.getName()) + " -> " + stripTags(hero.getName(true)));
            }
        }
        if (!first) obs.append(',');
        obs.append("{\"kind\":6,\"src_type\":0,\"src_idx\":0,\"tgt_type\":1,\"tgt_idx\":0}");
        descs.add("完成配装");
        appendStringArray(lbl, "action_descs", descs);
    }

    private static void appendStringArray(StringBuilder sb, String key, List<String> vals) {
        sb.append(',').append(jsonStr(key)).append(":[");
        for (int i = 0; i < vals.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(vals.get(i)));
        }
        sb.append(']');
    }



    private static String stripTags(String s) {
        return s == null ? "" : s.replaceAll("\\[[^\\]]+\\]", "").trim();
    }

    private static String jsonStr(String s) {
        if (s == null) return "\"\"";
        StringBuilder out = new StringBuilder(s.length() + 4);
        out.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"': out.append("\\\""); break;
                case '\\': out.append("\\\\"); break;
                case '\n': out.append("\\n"); break;
                case '\r': out.append("\\r"); break;
                case '\t': out.append("\\t"); break;
                default:
                    if (c < 0x20) out.append(String.format("\\u%04x", (int) c));
                    else out.append(c);
            }
        }
        out.append('"');
        return out.toString();
    }

    private static String extractObject(String json, String key) {
        String pat = "\"" + key + "\":{";
        int start = json.indexOf(pat);
        if (start < 0) return "{}";
        start += pat.length() - 1;
        int depth = 0;
        boolean quoted = false;
        for (int i = start; i < json.length(); i++) {
            char c = json.charAt(i);
            if (quoted && c == '\\') { i++; continue; }
            if (c == '"') quoted = !quoted;
            if (!quoted) {
                if (c == '{') depth++;
                else if (c == '}' && --depth == 0) return json.substring(start, i + 1);
            }
        }
        return "{}";
    }

    private static String extractArray(String json, String key) {
        String pat = "\"" + key + "\":[";
        int start = json.indexOf(pat);
        if (start < 0) return "[]";
        start += pat.length() - 1;
        int depth = 0;
        boolean quoted = false;
        for (int i = start; i < json.length(); i++) {
            char c = json.charAt(i);
            if (quoted && c == '\\') { i++; continue; }
            if (c == '"') quoted = !quoted;
            if (!quoted) {
                if (c == '[') depth++;
                else if (c == ']' && --depth == 0) return json.substring(start, i + 1);
            }
        }
        return "[]";
    }

    private static int extractInt(String json, String key, int def) {
        String pat = "\"" + key + "\":";
        int start = json.indexOf(pat);
        if (start < 0) return def;
        start += pat.length();
        int end = start;
        while (end < json.length() && (json.charAt(end) == '-' || Character.isDigit(json.charAt(end)))) end++;
        try { return Integer.parseInt(json.substring(start, end)); }
        catch (RuntimeException ignored) { return def; }
    }

    private static float extractFloat(String json, String key, float def) {
        String pat = "\"" + key + "\":";
        int start = json.indexOf(pat);
        if (start < 0) return def;
        start += pat.length();
        int end = start;
        while (end < json.length() && (json.charAt(end) == '-' || json.charAt(end) == '+' || json.charAt(end) == '.' || Character.isDigit(json.charAt(end)) || json.charAt(end) == 'E' || json.charAt(end) == 'e')) end++;
        try { return Float.parseFloat(json.substring(start, end)); }
        catch (RuntimeException ignored) { return def; }
    }

    private static List<String> arrayObjects(String json) {
        List<String> values = new ArrayList<>();
        boolean quoted = false;
        int depth = 0, start = -1;
        for (int i = 0; i < json.length(); i++) {
            char c = json.charAt(i);
            if (quoted && c == '\\') { i++; continue; }
            if (c == '"') quoted = !quoted;
            if (quoted) continue;
            if (c == '{') { if (depth++ == 0) start = i; }
            else if (c == '}' && depth > 0 && --depth == 0 && start >= 0) values.add(json.substring(start, i + 1));
        }
        return values;
    }

    private static void drawInGameGuides(ShapeRenderer sr) {
        DungeonScreen ds = DungeonScreen.get();
        if (ds == null || Main.stage == null) return;
        String phase = extractString(hudGuide, "phase", "");
        if ("ROLLING".equals(phase)) drawLockGuides(sr, ds);
        if ("TARGETING".equals(phase)) drawTargetGuide(sr, ds);
        if ("EQUIP_PHASE".equals(phase)) drawEquipmentGuides(sr, ds);
        drawOptionGuides(sr, ds, phase);
    }

    private static void drawLockGuides(ShapeRenderer sr, DungeonScreen ds) {
        List<String> locks = parseIntArray(extractArray(hudGuide, "locks"));
        EntContainer heroes = ds.hero;
        if (heroes == null) return;
        List<Ent> ents = heroes.getEntities();
        for (int i = 0; i < Math.min(locks.size(), ents.size()); i++) {
            int decision = Integer.parseInt(locks.get(i));
            if (decision < 0 || !(ents.get(i).getEntPanel() instanceof EntPanelCombat)) continue;
            EntPanelCombat panel = (EntPanelCombat) ents.get(i).getEntPanel();
            if (panel.getStage() == null || panel.dieHolder == null) continue;
            Vector2 c = panel.dieHolder.localToStageCoordinates(new Vector2(panel.dieHolder.getWidth() * 0.5f, panel.dieHolder.getHeight() * 0.5f));
            sr.setColor(decision == 1 ? Color.GREEN : Color.ORANGE);
            sr.circle(c.x, c.y, 12f, 16);
            sr.setColor(Color.WHITE);
            String prob = String.format(java.util.Locale.ROOT, "%.0f%%", extractArray(hudGuide, "lock_probs").length() > 2 ? arrayNumberAt(extractArray(hudGuide, "lock_probs"), i) * 100f : 0f);
            drawGuideLabel(sr, prob, c.x + 12f, c.y + 10f, decision == 1 ? Color.GREEN : Color.ORANGE);
        }
    }

    private static void drawTargetGuide(ShapeRenderer sr, DungeonScreen ds) {
        String target = extractObject(hudGuide, "target");
        if ("{}".equals(target)) return;
        int kind = extractInt(target, "kind", -1);
        int srcType = extractInt(target, "src_type", 0);
        int srcIdx = extractInt(target, "src_idx", -1);
        int tgtType = extractInt(target, "tgt_type", 0);
        int tgtIdx = extractInt(target, "tgt_idx", -1);
        Actor src = sourceActor(ds, kind, srcType, srcIdx);
        Actor tgt = indexedEntityActor(ds, tgtType, tgtIdx);
        if (src == null || tgt == null || src.getStage() == null || tgt.getStage() == null) return;
        Vector2 a = src.localToStageCoordinates(new Vector2(src.getWidth() * 0.5f, src.getHeight() * 0.5f));
        Vector2 b = tgt.localToStageCoordinates(new Vector2(tgt.getWidth() * 0.5f, tgt.getHeight() * 0.5f));
        sr.setColor(new Color(1f, 0.82f, 0.16f, 0.95f));
        Gdx.gl.glLineWidth(3f);
        sr.line(a, b);
        sr.circle(b.x, b.y, 11f, 16);
        Gdx.gl.glLineWidth(1f);
        drawGuideLabel(sr, String.format(java.util.Locale.ROOT, "TOP1 %.0f%%", extractFloat(target, "prob", 0f) * 100f), b.x, b.y + 15f, Color.GOLD);
    }

    private static Actor sourceActor(DungeonScreen ds, int kind, int type, int index) {
        if (kind == 1 || type == 2) {
            if (ds.abilityHolder == null || index < 0) return null;
            Ability ability = ds.abilityHolder.getByIndex(index);
            if (ability == null) return null;
            List<Actor> candidates = new ArrayList<>();
            collectActors(ds.abilityHolder, candidates);
            for (Actor actor : candidates) {
                if (actor.getClass().getSimpleName().contains("Ability")) {
                    for (Field field : actor.getClass().getDeclaredFields()) {
                        if (!Ability.class.isAssignableFrom(field.getType())) continue;
                        try {
                            field.setAccessible(true);
                            if (field.get(actor) == ability) return actor;
                        } catch (ReflectiveOperationException ignored) {
                            // Try another field or the stable list-order fallback.
                        }
                    }
                }
            }
            for (Actor actor : candidates) {
                if (actor.getClass().getSimpleName().contains("Ability") && index-- == 0) return actor;
            }
            return null;
        }
        return indexedEntityActor(ds, type == 0 ? 1 : type, index);
    }

    private static Actor indexedEntityActor(DungeonScreen ds, int type, int index) {
        if (index < 0) return null;
        EntContainer container = type == 1 ? ds.hero : type == 2 ? ds.enemy : null;
        if (container == null || index >= container.getEntities().size()) return null;
        Ent ent = container.getEntities().get(index);
        return ent != null ? ent.getEntPanel() : null;
    }

    private static void drawEquipmentGuides(ShapeRenderer sr, DungeonScreen ds) {
        String equip = extractObject(hudGuide, "equip");
        if ("{}".equals(equip)) return;
        List<String> assignments = arrayObjects(extractArray(equip, "assignments"));
        if (assignments.isEmpty()) return;
        String assignment = assignments.get(0);
        int bagIdx = extractInt(assignment, "bag_idx", -1);
        int heroIdx = extractInt(assignment, "hero_idx", -1);
        ItemHeroPanel itemPanel = findBagItemOnStage(bagIdx);
        if (itemPanel == null || heroIdx < 0) return;
        DungeonContext ctx = ds.getDungeonContext();
        if (ctx == null || heroIdx >= ctx.getParty().getHeroes().size()) return;
        Hero targetHero = ctx.getParty().getHeroes().get(heroIdx);
        PartyManagementPanel partyPanel = findPartyManagementPanel(stageRoot());
        Actor heroPanel = findHeroInventoryPanel(partyPanel, targetHero);
        if (heroPanel == null) return;
        if (itemPanel.getStage() == null || heroPanel.getStage() == null) return;
        Vector2 from = itemPanel.localToStageCoordinates(new Vector2(itemPanel.getWidth() * 0.5f, itemPanel.getHeight() * 0.5f));
        Vector2 to = heroPanel.localToStageCoordinates(new Vector2(heroPanel.getWidth() * 0.5f, heroPanel.getHeight() * 0.5f));
        sr.setColor(Color.GOLD);
        Gdx.gl.glLineWidth(3f);
        sr.line(from, to);
        sr.circle(to.x, to.y, 10f, 14);
        Gdx.gl.glLineWidth(1f);
    }

    private static Actor stageRoot() {
        if (Main.stage == null || Main.stage.getActors().size == 0) return null;
        return Main.stage.getActors().first();
    }

    private static Actor findChoosableOnStage(Choosable choice) {
        if (Main.stage == null) return null;
        for (Actor root : Main.stage.getActors()) {
            Actor match = findChoosableActor(root, choice);
            if (match != null) return match;
        }
        return null;
    }

    private static boolean hasVisibleInventoryPanel() {
        if (Main.stage == null) return false;
        for (Actor root : Main.stage.getActors()) {
            List<Actor> actors = new ArrayList<>();
            collectActors(root, actors);
            for (Actor actor : actors) {
                if (actor instanceof ItemHeroPanel
                        && actor.getParent() instanceof com.tann.dice.screens.generalPanels.InventoryPanel
                        && actor.getStage() != null) return true;
            }
        }
        return false;
    }

    private static ItemHeroPanel findBagItemOnStage(int bagIdx) {
        if (Main.stage == null) return null;
        for (Actor root : Main.stage.getActors()) {
            ItemHeroPanel match = findBagItemPanel(root, bagIdx);
            if (match != null) return match;
        }
        return null;
    }

    private static ItemHeroPanel findBagItemPanel(Actor root, int bagIdx) {
        if (root == null || bagIdx < 0) return null;
        List<Item> bag = DungeonScreen.get().getDungeonContext().getParty().getItems(false);
        if (bagIdx >= bag.size()) return null;
        Item wanted = bag.get(bagIdx);
        List<Actor> actors = new ArrayList<>();
        collectActors(root, actors);
        for (Actor actor : actors) {
            if (actor instanceof ItemHeroPanel) {
                ItemHeroPanel panel = (ItemHeroPanel) actor;
                if (panel.item == wanted && panel.getParent() instanceof com.tann.dice.screens.generalPanels.InventoryPanel) return panel;
            }
        }
        return null;
    }

    private static Actor findChoosableActor(Actor root, Choosable choice) {
        if (root == null || choice == null) return null;
        if (root instanceof com.badlogic.gdx.scenes.scene2d.Group) {
            for (Actor child : ((com.badlogic.gdx.scenes.scene2d.Group) root).getChildren()) {
                for (Field field : child.getClass().getDeclaredFields()) {
                    if (!Choosable.class.isAssignableFrom(field.getType())) continue;
                    try {
                        field.setAccessible(true);
                        if (field.get(child) == choice) return child;
                    } catch (ReflectiveOperationException ignored) {
                        // Inspect nested actors below.
                    }
                }
                Actor nested = findChoosableActor(child, choice);
                if (nested != null) return nested;
            }
        }
        return null;
    }

    private static PartyManagementPanel findPartyManagementPanel(Actor root) {
        if (root == null) return null;
        if (root instanceof PartyManagementPanel) return (PartyManagementPanel) root;
        if (root instanceof com.badlogic.gdx.scenes.scene2d.Group) {
            for (Actor child : ((com.badlogic.gdx.scenes.scene2d.Group) root).getChildren()) {
                PartyManagementPanel found = findPartyManagementPanel(child);
                if (found != null) return found;
            }
        }
        return null;
    }

    private static Actor findHeroInventoryPanel(PartyManagementPanel panel, Hero hero) {
        if (panel == null || hero == null) return null;
        try {
            Field field = PartyManagementPanel.class.getDeclaredField("entityPanelInventories");
            field.setAccessible(true);
            Object value = field.get(panel);
            if (!(value instanceof List<?>)) return null;
            for (Object candidate : (List<?>) value) {
                if (candidate instanceof com.tann.dice.screens.dungeon.panels.Explanel.EntPanelInventory) {
                    com.tann.dice.screens.dungeon.panels.Explanel.EntPanelInventory panelEntity =
                            (com.tann.dice.screens.dungeon.panels.Explanel.EntPanelInventory) candidate;
                    if (panelEntity.ent == hero) return panelEntity;
                }
            }
        } catch (ReflectiveOperationException ignored) {
            return null;
        }
        return null;
    }

    private static List<?> getPartyHeroPanels(PartyManagementPanel panel) {
        try {
            Field field = PartyManagementPanel.class.getDeclaredField("entityPanelInventories");
            field.setAccessible(true);
            Object value = field.get(panel);
            return value instanceof List<?> ? (List<?>) value : java.util.Collections.emptyList();
        } catch (ReflectiveOperationException ignored) {
            return java.util.Collections.emptyList();
        }
    }

    private static void drawOptionGuides(ShapeRenderer sr, DungeonScreen ds, String phase) {
        if (phase.startsWith("LEVEL_END") || "PARTY_SELECT".equals(phase)) {
            List<String> options = arrayObjects(extractArray(hudGuide, "options"));
            Phase current = PhaseManager.get().getPhase();
            ChoicePhase choice = current instanceof ChoicePhase ? (ChoicePhase) current : null;
            if (choice == null) return;
            try {
                Object rawMap = CHOICE_ACTOR_MAP_FIELD != null ? CHOICE_ACTOR_MAP_FIELD.get(choice) : null;
                java.util.Map<?, ?> choiceActors = rawMap instanceof java.util.Map<?, ?>
                        ? (java.util.Map<?, ?>) rawMap : java.util.Collections.emptyMap();
                List<Choosable> choices = choice.getOptions();
                for (String opt : options) {
                    int idx = extractInt(opt, "idx", -1);
                    if (idx < 0 || idx >= choices.size()) continue;
                    Actor actor = (Actor) choiceActors.get(choices.get(idx));
                    if (actor == null || actor.getStage() == null) {
                        actor = findChoosableOnStage(choices.get(idx));
                    }
                    if (actor == null || actor.getStage() == null) continue;
                    Vector2 c = actor.localToStageCoordinates(new Vector2(actor.getWidth() * 0.5f, actor.getHeight() * 0.5f));
                    float prob = extractFloat(opt, "prob", 0f);
                    boolean first = !options.isEmpty() && options.get(0) == opt;
                    drawGuideLabel(sr, String.format(java.util.Locale.ROOT, "%s %.0f%%", first ? "TOP1" : "", prob * 100f), c.x, c.y + actor.getHeight() * 0.5f + 14f, first ? Color.GOLD : Color.WHITE);
                    sr.setColor(first ? Color.GOLD : Color.WHITE);
                    if (first) {
                        Vector2 lowerLeft = actor.localToStageCoordinates(new Vector2(0f, 0f));
                        sr.rect(lowerLeft.x, lowerLeft.y, actor.getWidth(), actor.getHeight());
                    }
                }
            } catch (IllegalAccessException ignored) {
                return;
            }
        }
    }

    private static final class GuideLabel {
        final String text;
        final float x;
        final float y;
        final Color color;
        GuideLabel(String text, float x, float y, Color color) {
            this.text = text;
            this.x = x;
            this.y = y;
            this.color = color;
        }
    }

    private static void drawGuideLabels(Batch batch) {
        for (GuideLabel label : AdvisorHudActor.guideLabels) {
            LiveAdvisorLauncher.hudFont.setColor(label.color);
            LiveAdvisorLauncher.hudFont.draw(batch, label.text, label.x, label.y);
        }
    }


    private static void collectActors(Actor root, List<Actor> out) {
        out.add(root);
        if (root instanceof com.badlogic.gdx.scenes.scene2d.Group) {
            com.badlogic.gdx.scenes.scene2d.Group group = (com.badlogic.gdx.scenes.scene2d.Group) root;
            for (Actor child : group.getChildren()) collectActors(child, out);
        }
    }

    private static void drawGuideLabel(ShapeRenderer sr, String text, float x, float y, Color color) {
        if (Main.stage == null) return;
        // Label positions are stored in stage coordinates and drawn after ShapeRenderer restores the Batch.
        if (Main.stage.getActors().size > 0) {
            for (Actor actor : Main.stage.getActors()) {
                if (actor instanceof AdvisorHudActor) {
                    ((AdvisorHudActor) actor).guideLabels.add(new GuideLabel(text, x, y, color));
                    break;
                }
            }
        }
    }

    private static List<String> parseIntArray(String json) {
        List<String> out = new ArrayList<>();
        for (String s : json.replace("[", "").replace("]", "").split(",")) if (!s.trim().isEmpty()) out.add(s.trim());
        return out;
    }

    private static float arrayNumberAt(String json, int index) {
        List<String> values = parseIntArray(json);
        if (index < 0 || index >= values.size()) return 0f;
        try { return Float.parseFloat(values.get(index)); }
        catch (RuntimeException ignored) { return 0f; }
    }

    private static String extractString(String json, String key, String def) {
        String pat = "\"" + key + "\":\"";
        int idx = json.indexOf(pat);
        if (idx < 0) return def;
        int start = idx + pat.length();
        StringBuilder sb = new StringBuilder();
        for (int i = start; i < json.length(); i++) {
            char c = json.charAt(i);
            if (c == '\\' && i + 1 < json.length()) {
                char n = json.charAt(++i);
                if (n == 'n') sb.append('\n');
                else if (n == 't') sb.append('\t');
                else sb.append(n);
            } else if (c == '"') {
                return sb.toString();
            } else {
                sb.append(c);
            }
        }
        return def;
    }
}
