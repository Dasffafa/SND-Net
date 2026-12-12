import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.Input;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3Application;
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3ApplicationConfiguration;
import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.graphics.GL20;
import com.badlogic.gdx.graphics.g2d.Batch;
import com.badlogic.gdx.graphics.glutils.ShapeRenderer;
import com.badlogic.gdx.scenes.scene2d.Actor;
import com.badlogic.gdx.scenes.scene2d.Touchable;
import com.tann.dice.Main;
import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.EntSize;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.Monster;
import com.tann.dice.gameplay.content.ent.die.Die;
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
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicReference;

/**
 * 实机监听分析器（不接管任何操作，玩家自由游玩原版桌面窗口）。
 * 实时监听游戏内阶段/局面/骰面/选项变化，将与训练完全一致的原始 obs JSON
 * 与人类可读对照标签推送给 Python 端的 live_advisor.py 进行模型推理与全概率分析。
 */
public class LiveAdvisorLauncher {

    private static volatile String hudStatus = "SND-Net Live Advisor (F8: toggle)";
    private static volatile String hudDetail = "Play normally; AI output is in terminal";
    private static volatile boolean showHud = false;

    private static final Field AND_HAVE_ALL_FIELD;
    static {
        Field f = null;
        try {
            f = AndChoosable.class.getDeclaredField("haveAll");
            f.setAccessible(true);
        } catch (Exception ignored) {
            f = null;
        }
        AND_HAVE_ALL_FIELD = f;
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

        AdvisorHudActor() {
            setTouchable(Touchable.disabled);
        }

        @Override
        public void draw(Batch batch, float parentAlpha) {
            if (getStage() == null) return;
            if (Gdx.input.isKeyJustPressed(Input.Keys.F8)) {
                showHud = !showHud;
            }
            if (!showHud) return;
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
            Gdx.gl.glDisable(GL20.GL_BLEND);
            batch.begin();

            if (TannFont.font != null) {
                batch.setColor(Color.GOLD);
                TannFont.font.drawString(batch, hudStatus, 6f, sh - 11f);
                batch.setColor(Color.WHITE);
                TannFont.font.drawString(batch, hudDetail, 6f, sh - 22f);
            }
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
                Thread.sleep(120);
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
        EffType[] ets = EffType.values();
        StringBuilder eb = new StringBuilder("[");
        for (int i = 0; i < ets.length; i++) {
            if (i > 0) eb.append(',');
            eb.append(jsonStr(ets[i].name()));
        }
        for (String bn : HeadlessGymServer.BLANK_SUBTYPE_NAMES) {
            eb.append(',').append(jsonStr(bn));
        }
        eb.append(']');

        Keyword[] kws = Keyword.values();
        StringBuilder kb = new StringBuilder("[");
        for (int i = 0; i < kws.length; i++) {
            if (i > 0) kb.append(',');
            kb.append(jsonStr(kws[i].getName()));
        }
        kb.append(']');

        return "{\"event\":\"hello\",\"ok\":true"
                + ",\"num_eff_types\":" + (ets.length + HeadlessGymServer.BLANK_SUBTYPE_NAMES.length)
                + ",\"num_keywords\":" + kws.length
                + ",\"num_hero_cols\":" + HeroCol.values().length
                + ",\"num_ent_sizes\":" + EntSize.values().length
                + ",\"eff_names\":" + eb
                + ",\"kw_names\":" + kb
                + "}";
    }

    private static String captureStateOnRenderThread() {
        DungeonScreen ds = DungeonScreen.get();
        if (ds == null) return null;
        Phase p = PhaseManager.get().getPhase();
        if (p == null) return null;

        // 动画过渡中不采样，等骰子停稳/特效播完再快照
        if (p instanceof DamagePhase || p instanceof EnemyRollingPhase) return null;
        if (ds.rollManager != null && !ds.rollManager.allDiceStopped()) return null;
        FightLog fl = ds.getFightLog();
        if (fl == null) return null;
        if (fl.anyHidingVisual()) return null;

        boolean supported = (p instanceof PlayerRollingPhase)
                || (p instanceof TargetingPhase)
                || (p instanceof ChoicePhase)
                || (p instanceof RunEndPhase);
        if (!supported) return null;

        Snapshot present = fl.getSnapshot(FightLog.Temporality.Present);
        Snapshot future = fl.getSnapshot(FightLog.Temporality.Future);
        DungeonContext ctx = ds.getDungeonContext();
        if (ctx == null) ctx = DungeonScreen.getCurrentContextIfInGame();

        boolean done = (p instanceof RunEndPhase);
        String phaseName = "TARGETING";
        if (p instanceof PlayerRollingPhase) {
            phaseName = "ROLLING";
        } else if (p instanceof ChoicePhase) {
            List<Choosable> opts = ((ChoicePhase) p).getOptions();
            boolean isHero = false;
            if (opts != null && !opts.isEmpty()) {
                Choosable first = opts.get(0);
                isHero = (first instanceof HeroType) || (first instanceof LevelupHeroChoosable);
            }
            phaseName = isHero ? "LEVEL_END_HERO" : "LEVEL_END_ITEM";
        }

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

        obs.append(",\"modifiers\":[");
        lbl.append("{\"phase_class\":").append(jsonStr(p.getClass().getSimpleName()));
        lbl.append(",\"mod_names\":[");
        if (ctx != null) {
            List<Modifier> mods = ctx.getCurrentModifiers();
            for (int i = 0; i < mods.size(); i++) {
                if (i > 0) { obs.append(','); lbl.append(','); }
                String mn = mods.get(i).getName();
                obs.append(Math.floorMod(mn.hashCode(), 512));
                lbl.append(jsonStr(stripTags(mn)));
            }
        }
        obs.append(']');
        lbl.append(']');

        // Global end-turn death summary
        HeadlessGymServer.appendGlobalEndTurnSummary(obs, present, future);

        // Heroes
        List<Ent> heroEnts = new ArrayList<>();
        obs.append(",\"heroes\":[");
        lbl.append(",\"hero_names\":[");
        List<String> heroUpDescs = new ArrayList<>();
        List<String> heroItemsSummary = new ArrayList<>();
        if (present != null) {
            List<EntState> hStates = present.getStates(true, null);
            for (int i = 0; i < hStates.size(); i++) {
                if (i > 0) { obs.append(','); lbl.append(','); }
                EntState hs = hStates.get(i);
                Hero h = (Hero) hs.getEnt();
                heroEnts.add(h);
                EntState fhs = future != null ? future.getState(h) : null;
                int openSlots = Math.max(0, h.getNumberItemSlots() - h.getItems().size());
                HeadlessGymServer.appendHeroJson(obs, h, hs, fhs, hs.isUsed(), false, openSlots);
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
        if (present != null) {
            List<EntState> mStates = present.getStates(false, null);
            for (int i = 0; i < mStates.size(); i++) {
                if (i > 0) { obs.append(','); lbl.append(','); }
                EntState ms = mStates.get(i);
                monsterEnts.add(ms.getEnt());
                HeadlessGymServer.appendMonsterJson(obs, ms, present, future, heroEnts);
                lbl.append(jsonStr(stripTags(ms.getEnt().getName(true))));
                int upIdx = ms.getEnt().getDie().getSideIndex();
                List<EntSideState> sides = ms.getAllSideStates();
                String mDesc = (upIdx >= 0 && upIdx < sides.size()) ? stripTags(sides.get(upIdx).describe()) : "";
                monIntentDescs.add(mDesc);
            }
            List<Monster> reinf = present.getReinforcements();
            if (reinf != null) {
                for (int i = 0; i < reinf.size(); i++) {
                    if (!mStates.isEmpty() || i > 0) { obs.append(','); lbl.append(','); }
                    Monster rm = reinf.get(i);
                    EntState rms = new EntState(rm, null, ctx != null ? ctx.getModifierGlobalsIncludingLinked() : new ArrayList<>());
                    HeadlessGymServer.appendPreviewMonsterJson(obs, rms, true);
                    lbl.append(jsonStr("[增援] " + stripTags(rm.getName(true))));
                    monIntentDescs.add("增援待命");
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
        if (p instanceof ChoicePhase) {
            List<Choosable> opts = ((ChoicePhase) p).getOptions();
            if (opts != null) {
                for (int i = 0; i < opts.size(); i++) {
                    if (i > 0) obs.append(',');
                    Choosable c = opts.get(i);
                    int optType = (c instanceof HeroType || c instanceof LevelupHeroChoosable) ? 0
                            : (c instanceof Item) ? 1
                            : (c instanceof Modifier) ? 2 : 3;
                    int col = -1;
                    if (c instanceof HeroType) col = ((HeroType) c).heroCol.ordinal();
                    else if (c instanceof LevelupHeroChoosable) col = ((LevelupHeroChoosable) c).getHeroType().heroCol.ordinal();
                    obs.append("{\"type\":").append(optType)
                            .append(",\"tier\":").append(c.getTier())
                            .append(",\"col\":").append(col)
                            .append(",\"hero_idx\":-1,\"slot_idx\":").append(c.isPositive() ? 1 : 0)
                            .append(",\"prior\":0.0");
                    appendOptionDetailJson(obs, c, ctx, present);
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

    private static void appendStringArray(StringBuilder sb, String key, List<String> vals) {
        sb.append(',').append(jsonStr(key)).append(":[");
        for (int i = 0; i < vals.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(vals.get(i)));
        }
        sb.append(']');
    }

    private static void appendHeroJson(StringBuilder sb, Hero h, EntState hs, EntState fhs) {
        int openSlots = Math.max(0, h.getNumberItemSlots() - h.getItems().size());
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
        sb.append(",\"is_equip_target\":0");
        sb.append(",\"open_slots\":").append(openSlots);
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
            if (targeters != null && targeters.contains(m)) {
                tgtHeroIdx = i;
                break;
            }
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
        if (eff == null) {
            sb.append("{\"t\":0,\"v\":0,\"kw\":[]}");
            return;
        }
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

    @SuppressWarnings("unchecked")
    private static void collectChoosableDetails(
            Choosable c,
            int depth,
            DungeonContext ctx,
            List<HeroType> outHeroTypes,
            List<Integer> outTraits,
            List<Integer> outKws,
            List<Integer> outMods,
            List<Ability> outAbilities,
            float[] subCounts
    ) {
        if (c == null || depth > 4) return;
        if (c instanceof AndChoosable && AND_HAVE_ALL_FIELD != null) {
            try {
                Object val = AND_HAVE_ALL_FIELD.get(c);
                if (val instanceof List<?>) {
                    for (Object child : (List<?>) val) {
                        if (child instanceof Choosable) {
                            collectChoosableDetails((Choosable) child, depth + 1, ctx, outHeroTypes, outTraits, outKws, outMods, outAbilities, subCounts);
                        }
                    }
                    return;
                }
            } catch (Exception ignored) {
            }
        }
        if (c instanceof OrChoosable) {
            subCounts[8] = 1f;
            List<Choosable> all = ((OrChoosable) c).getAll();
            if (all != null) {
                for (Choosable child : all) {
                    collectChoosableDetails(child, depth + 1, ctx, outHeroTypes, outTraits, outKws, outMods, outAbilities, subCounts);
                }
            }
            return;
        }
        HeroType ht = null;
        if (c instanceof HeroType) ht = (HeroType) c;
        else if (c instanceof LevelupHeroChoosable) ht = ((LevelupHeroChoosable) c).getHeroType();
        if (ht != null) {
            subCounts[6] += 1f;
            outHeroTypes.add(ht);
            Ability ab = ht.getAbility();
            if (ab != null) outAbilities.add(ab);
            try {
                Hero dummy = ht.makeEnt();
                EntState fresh = new EntState(dummy, null, ctx != null ? ctx.getModifierGlobalsIncludingLinked() : new ArrayList<>());
                for (Personal p : fresh.getActivePersonals()) {
                    outTraits.add(Math.floorMod(p.getClass().getSimpleName().hashCode(), 512));
                }
            } catch (Exception ignored) {
            }
            return;
        }
        if (c instanceof Item) {
            Item it = (Item) c;
            subCounts[0] += 1f;
            subCounts[1] += Math.max(0, it.getTier());
            for (Personal p : it.getPersonals()) {
                outTraits.add(Math.floorMod(p.getClass().getSimpleName().hashCode(), 512));
            }
            for (Keyword kw : it.getReferencedKeywords()) {
                outKws.add(kw.ordinal());
            }
            Ability ab = it.getAbility();
            if (ab != null) outAbilities.add(ab);
            return;
        }
        if (c instanceof Modifier) {
            Modifier m = (Modifier) c;
            String mName = m.getName() != null ? m.getName() : m.getClass().getSimpleName();
            outMods.add(Math.floorMod(mName.hashCode(), 512));
            if (m.isPositive()) {
                subCounts[4] += 1f;
                subCounts[5] += Math.max(0f, m.getModTier());
            } else {
                subCounts[2] += 1f;
                subCounts[3] += Math.abs(m.getModTier());
            }
            return;
        }
        ChoosableType ct = c.getType();
        if (ct == ChoosableType.Random || ct == ChoosableType.RandomRange) {
            subCounts[7] = 1f;
            if (c.isPositive()) {
                subCounts[0] += 1f;
                subCounts[1] += Math.max(0, c.getTier());
            } else {
                subCounts[2] += 1f;
                subCounts[3] += Math.abs(c.getModTier());
            }
        }
    }

    private static void appendOptionDetailJson(StringBuilder sb, Choosable c, DungeonContext ctx, Snapshot present) {
        ChoosableType ct = c.getType();
        int ctOrd = ct != null ? ct.ordinal() : -1;
        int isPotion = (c instanceof Item && ((Item) c).isPotion()) ? 1 : 0;
        float modTier = c.getModTier();

        List<HeroType> heroTypes = new ArrayList<>();
        List<Integer> traitHashes = new ArrayList<>();
        List<Integer> kwOrds = new ArrayList<>();
        List<Integer> modHashes = new ArrayList<>();
        List<Ability> abilities = new ArrayList<>();
        float[] subCounts = new float[9];
        collectChoosableDetails(c, 0, ctx, heroTypes, traitHashes, kwOrds, modHashes, abilities, subCounts);

        int heroMaxHp = 0;
        List<EntSideState> heroSides = null;
        if (!heroTypes.isEmpty()) {
            try {
                Hero dummy = heroTypes.get(0).makeEnt();
                EntState fresh = new EntState(dummy, null, ctx != null ? ctx.getModifierGlobalsIncludingLinked() : new ArrayList<>());
                heroMaxHp = fresh.getMaxHp();
                heroSides = fresh.getAllSideStates();
            } catch (Exception ignored) {
                heroSides = null;
            }
        }

        sb.append(",\"choosable_type\":").append(ctOrd);
        sb.append(",\"is_potion\":").append(isPotion);
        sb.append(",\"mod_tier\":").append(modTier);
        sb.append(",\"max_hp\":").append(heroMaxHp);

        sb.append(",\"sides\":[");
        if (heroSides != null) {
            for (int i = 0; i < Math.min(6, heroSides.size()); i++) {
                if (i > 0) sb.append(',');
                HeadlessGymServer.appendEffJson(sb, heroSides.get(i).getCalculatedEffect());
            }
        }
        sb.append(']');

        sb.append(",\"traits\":[");
        for (int i = 0; i < Math.min(12, traitHashes.size()); i++) {
            if (i > 0) sb.append(',');
            sb.append(traitHashes.get(i));
        }
        sb.append(']');

        sb.append(",\"kw\":[");
        for (int i = 0; i < Math.min(8, kwOrds.size()); i++) {
            if (i > 0) sb.append(',');
            sb.append(kwOrds.get(i));
        }
        sb.append(']');

        sb.append(",\"mods\":[");
        for (int i = 0; i < Math.min(8, modHashes.size()); i++) {
            if (i > 0) sb.append(',');
            sb.append(modHashes.get(i));
        }
        sb.append(']');

        sb.append(",\"sub_counts\":[");
        for (int i = 0; i < subCounts.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(subCounts[i]);
        }
        sb.append(']');

        if (!abilities.isEmpty()) {
            Ability ab = abilities.get(0);
            boolean isTactic = ab instanceof Tactic;
            int cost = isTactic ? 0 : (present != null ? present.getAbilityCost(ab) : 0);
            Eff eff = present != null ? ab.getDerivedEffects(present) : null;
            sb.append(",\"ab\":{\"cost\":").append(cost)
                    .append(",\"is_tactic\":").append(isTactic ? 1 : 0)
                    .append(",\"eff\":");
            HeadlessGymServer.appendEffJson(sb, eff);
            HeadlessGymServer.appendAbilityEffExtras(sb, eff);
            sb.append('}');
        } else {
            sb.append(",\"ab\":null");
        }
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
