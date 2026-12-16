import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.backends.headless.HeadlessApplication;
import com.badlogic.gdx.backends.headless.HeadlessApplicationConfiguration;
import com.badlogic.gdx.files.FileHandle;
import com.badlogic.gdx.graphics.GL20;
import com.badlogic.gdx.graphics.PerspectiveCamera;
import com.badlogic.gdx.graphics.Pixmap;
import com.badlogic.gdx.graphics.Texture;
import com.badlogic.gdx.graphics.TextureData;
import com.badlogic.gdx.graphics.g2d.TextureAtlas;
import com.badlogic.gdx.physics.bullet.Bullet;
import com.badlogic.gdx.utils.Array;
import com.tann.dice.Main;
import com.tann.dice.gameplay.battleTest.BattleTestUtils;
import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.Monster;
import com.tann.dice.gameplay.content.ent.die.Die;
import com.tann.dice.gameplay.content.ent.die.EntDie;
import com.tann.dice.gameplay.content.ent.die.side.EntSide;
import com.tann.dice.gameplay.content.ent.group.Party;
import com.tann.dice.gameplay.content.ent.group.PartyLayoutType;
import com.tann.dice.gameplay.content.ent.type.HeroType;
import com.tann.dice.gameplay.content.ent.type.MonsterType;
import com.tann.dice.gameplay.content.ent.type.lib.EntTypeUtils;
import com.tann.dice.gameplay.content.ent.type.lib.HeroTypeLib;
import com.tann.dice.gameplay.content.ent.type.lib.MonsterTypeLib;
import com.tann.dice.gameplay.content.gen.pipe.PipeUtils;
import com.tann.dice.gameplay.content.item.Item;
import com.tann.dice.gameplay.content.item.ItemLib;
import com.tann.dice.gameplay.context.DungeonContext;
import com.tann.dice.gameplay.context.config.ContextConfig;
import com.tann.dice.gameplay.effect.eff.Eff;
import com.tann.dice.gameplay.effect.eff.EffType;
import com.tann.dice.gameplay.effect.eff.TargetingType;
import com.tann.dice.gameplay.effect.eff.keyword.KUtils;
import com.tann.dice.gameplay.effect.eff.keyword.Keyword;
import com.tann.dice.gameplay.effect.targetable.DieTargetable;
import com.tann.dice.gameplay.effect.targetable.Targetable;
import com.tann.dice.gameplay.effect.targetable.ability.Ability;
import com.tann.dice.gameplay.effect.targetable.ability.AbilityUtils;
import com.tann.dice.gameplay.effect.targetable.ability.spell.Spell;
import com.tann.dice.gameplay.effect.targetable.ability.spell.SpellUtils;
import com.tann.dice.gameplay.effect.targetable.ability.tactic.Tactic;
import com.tann.dice.gameplay.fightLog.EntSideState;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.FightLog;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.fightLog.command.DieCommand;
import com.tann.dice.gameplay.mode.Mode;
import com.tann.dice.gameplay.modifier.Modifier;
import com.tann.dice.gameplay.modifier.ModifierLib;
import com.tann.dice.gameplay.phase.Phase;
import com.tann.dice.gameplay.phase.endPhase.runEnd.RunEndPhase;
import com.tann.dice.gameplay.phase.levelEndPhase.LevelEndPhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.challenge.ChallengePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.challenge.ChallengeReward;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.challenge.ChallengeType;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.ChoicePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.ChoiceType;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.Choosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.ChoosableUtils;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.special.LevelupHeroChoosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.special.SkipChoosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.meta.TransformPhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.misc.HeroChangePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.misc.ItemCombinePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.misc.PositionSwapPhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.trade.TradePhase;
import com.tann.dice.gameplay.progress.MasterStats;
import com.tann.dice.gameplay.save.SaveState;
import com.tann.dice.gameplay.save.settings.Settings;
import com.tann.dice.gameplay.save.settings.option.OptionLib;
import com.tann.dice.gameplay.trigger.global.heroLevelupAffect.HeroGenType;
import com.tann.dice.platform.control.Control;
import com.tann.dice.platform.control.desktop.ItchControl;
import com.tann.dice.screens.dungeon.TargetingManager;
import com.tann.dice.statics.bullet.BulletStuff;
import com.tann.dice.util.Colours;
import com.tann.dice.util.Draw;
import com.tann.dice.util.tp.TP;
import com.tann.dice.util.ui.TextWriter;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import sun.misc.Unsafe;

/**
 * Pure-headless controller for Slice & Dice battles with zero animation/physics sleep.
 */
public class HeadlessBattleController {
    public static class HeadlessMain extends Main {
        public HeadlessMain(Control control) {
            super(null, control, false);
            this.settings = new Settings();
            this.masterStats = new MasterStats();
        }

        @Override public void create() {}
        @Override public void render() {}
        @Override public void resize(int width, int height) {}
        @Override public void pause() {}
        @Override public void resume() {}
        @Override public void dispose() {}
    }

    public static class LegalAction {
        public enum Kind { USE_DIE, CAST_ABILITY, END_TURN }

        public final Kind kind;
        public final Targetable targetable;
        public final Ent target; // null for untargeted effects or END_TURN

        public LegalAction(Kind kind, Targetable targetable, Ent target) {
            this.kind = kind;
            this.targetable = targetable;
            this.target = target;
        }

        @Override
        public String toString() {
            if (kind == Kind.END_TURN) return "END_TURN";
            String src = targetable.getSource() != null ? targetable.getSource().getName(true) : "Spell";
            String eff = targetable.getDerivedEffects().getType().toString()
                    + "(" + targetable.getDerivedEffects().getValue() + ")";
            String tgt = target != null ? target.getName(true) : "untargeted";
            return kind + "[" + src + ": " + eff + " -> " + tgt + "]";
        }
    }

    private static boolean initialized = false;
    private static HeadlessApplication app;

    // Fail-fast reflection handles verified at class load time so field renames never fail silently
    private static final Field CHOICE_TYPE_FIELD;
    private static final Field CHOICE_STYLE_FIELD;
    private static final Field CHOICE_VAL_FIELD;
    private static final Field TRADE_GAIN_FIELD;
    private static final Field CHALLENGE_REWARD_FIELD;
    private static final Field COMBINE_TYPE_FIELD;
    private static final Field SWAP_A_FIELD;
    private static final Field SWAP_B_FIELD;
    private static final Field HERO_CHANGE_INDEX_FIELD;
    private static final Field HERO_CHANGE_TYPE_FIELD;

    static {
        try {
            CHOICE_TYPE_FIELD = ChoicePhase.class.getDeclaredField("choiceType");
            CHOICE_TYPE_FIELD.setAccessible(true);
            CHOICE_STYLE_FIELD = ChoiceType.class.getDeclaredField("cs");
            CHOICE_STYLE_FIELD.setAccessible(true);
            CHOICE_VAL_FIELD = ChoiceType.class.getDeclaredField("v");
            CHOICE_VAL_FIELD.setAccessible(true);
            TRADE_GAIN_FIELD = TradePhase.class.getDeclaredField("gain");
            TRADE_GAIN_FIELD.setAccessible(true);
            CHALLENGE_REWARD_FIELD = ChallengePhase.class.getDeclaredField("challengeReward");
            CHALLENGE_REWARD_FIELD.setAccessible(true);
            COMBINE_TYPE_FIELD = ItemCombinePhase.class.getDeclaredField("combineType");
            COMBINE_TYPE_FIELD.setAccessible(true);
            SWAP_A_FIELD = PositionSwapPhase.class.getDeclaredField("swapA");
            SWAP_A_FIELD.setAccessible(true);
            SWAP_B_FIELD = PositionSwapPhase.class.getDeclaredField("swapB");
            SWAP_B_FIELD.setAccessible(true);
            HERO_CHANGE_INDEX_FIELD = HeroChangePhase.class.getDeclaredField("index");
            HERO_CHANGE_INDEX_FIELD.setAccessible(true);
            HERO_CHANGE_TYPE_FIELD = HeroChangePhase.class.getDeclaredField("type");
            HERO_CHANGE_TYPE_FIELD.setAccessible(true);
        } catch (NoSuchFieldException e) {
            throw new ExceptionInInitializerError(e);
        }
    }

    public static boolean isSkipChoosable(Choosable c) {
        return c == null
                || c instanceof SkipChoosable
                || ChoosableUtils.isMeta(c)
                || c == ModifierLib.byName("跳过")
                || c == ModifierLib.byName("skip");
    }

    /** Exact bytecode parity with {@link ChoiceType#checkValid(boolean)} for PointBuy. */
    public static boolean isValidPointBuySum(int sum, int v, boolean nonEmpty) {
        if (!nonEmpty) return false;
        if (v > 0 && (float) sum < (float) v * 0.7f) return false;
        if (v < 0 && (float) sum < (float) v * 1.5f) return false;
        return sum <= v;
    }

    public static class PendingDecision {
        public enum Kind {
            CHOICE,
            TRADE,
            CHALLENGE,
            ITEM_COMBINE,
            POSITION_SWAP,
            HERO_CHANGE
        }

        public final Kind kind;
        public final Phase rawPhase;
        public final String choiceStyle; // Number, UpToNumber, PointBuy, Optional
        public final int targetValue;    // count k or PointBuy budget v
        public final Set<Integer> chosenIndices = new HashSet<>();
        public List<Item> combineToLose;
        public Choosable combineReward;

        public PendingDecision(Kind kind, Phase rawPhase, String choiceStyle, int targetValue) {
            this(kind, rawPhase, choiceStyle, targetValue, null, null);
        }

        public PendingDecision(
                Kind kind,
                Phase rawPhase,
                String choiceStyle,
                int targetValue,
                List<Item> combineToLose,
                Choosable combineReward
        ) {
            this.kind = kind;
            this.rawPhase = rawPhase;
            this.choiceStyle = choiceStyle != null ? choiceStyle : "Number";
            this.targetValue = targetValue;
            this.combineToLose = combineToLose;
            this.combineReward = combineReward;
        }

        public int currentChosenTierSum() {
            if (!(rawPhase instanceof ChoicePhase)) return 0;
            List<Choosable> opts = ((ChoicePhase) rawPhase).getOptions();
            if (opts == null) return 0;
            int sum = 0;
            for (int idx : chosenIndices) {
                if (idx >= 0 && idx < opts.size()) {
                    sum += opts.get(idx).getTier();
                }
            }
            return sum;
        }

        public boolean canConfirmNow() {
            if ("UpToNumber".equals(choiceStyle)) {
                return true;
            }
            if ("PointBuy".equals(choiceStyle)) {
                return isValidPointBuySum(currentChosenTierSum(), targetValue, !chosenIndices.isEmpty());
            }
            return false;
        }

        /**
         * Subset-sum reachability DP so sequential PointBuy picking never enters a dead-end
         * combination from which {@link ChoiceType#checkValid(boolean)} is unreachable.
         */
        private boolean canReachValidPointBuyWith(int candidateIdx, Choosable candidate) {
            if (!(rawPhase instanceof ChoicePhase)) return false;
            List<Choosable> opts = ((ChoicePhase) rawPhase).getOptions();
            if (opts == null) return false;
            int baseSum = currentChosenTierSum() + candidate.getTier();
            if (targetValue >= 0) {
                if (candidate.getTier() <= 0 || baseSum > targetValue) return false;
                if (isValidPointBuySum(baseSum, targetValue, true)) return true;
                int maxCap = Math.max(0, targetValue - baseSum);
                boolean[] dp = new boolean[maxCap + 1];
                dp[0] = true;
                for (int i = 0; i < opts.size(); i++) {
                    if (i == candidateIdx || chosenIndices.contains(i)) continue;
                    Choosable other = opts.get(i);
                    if (other == null || ChoosableUtils.isMissingno(other)) continue;
                    int w = other.getTier();
                    if (w <= 0 || w > maxCap) continue;
                    for (int s = maxCap; s >= w; s--) {
                        if (dp[s - w]) dp[s] = true;
                    }
                }
                for (int s = 0; s <= maxCap; s++) {
                    if (dp[s] && isValidPointBuySum(baseSum + s, targetValue, true)) return true;
                }
                return false;
            } else {
                int minFloor = (int) Math.ceil(targetValue * 1.5f);
                if (candidate.getTier() >= 0 || baseSum < minFloor) return false;
                if (isValidPointBuySum(baseSum, targetValue, true)) return true;
                // Remaining needed decrease (in positive magnitude)
                int maxDrop = Math.max(0, baseSum - minFloor);
                boolean[] dp = new boolean[maxDrop + 1];
                dp[0] = true;
                for (int i = 0; i < opts.size(); i++) {
                    if (i == candidateIdx || chosenIndices.contains(i)) continue;
                    Choosable other = opts.get(i);
                    if (other == null || ChoosableUtils.isMissingno(other)) continue;
                    int drop = -other.getTier();
                    if (drop <= 0 || drop > maxDrop) continue;
                    for (int s = maxDrop; s >= drop; s--) {
                        if (dp[s - drop]) dp[s] = true;
                    }
                }
                for (int s = 0; s <= maxDrop; s++) {
                    if (dp[s] && isValidPointBuySum(baseSum - s, targetValue, true)) return true;
                }
                return false;
            }
        }

        public boolean canPickOption(int idx, Choosable c) {
            if (chosenIndices.contains(idx)) return false;
            if (c == null || ChoosableUtils.isMissingno(c)) return false;
            if ("PointBuy".equals(choiceStyle)) {
                return canReachValidPointBuyWith(idx, c);
            }
            return true;
        }
    }

    private final Random rng;
    private DungeonContext ctx;
    private FightLog fl;
    private int rerollsRemaining;
    private final List<Hero> usedHeroesThisTurn = new ArrayList<>();
    private final List<String> lastCantripEvents = new ArrayList<>();
    private final List<PendingDecision> pendingDecisions = new ArrayList<>();
    private boolean runEnded = false;
    private boolean runVictory = false;

    public HeadlessBattleController(long seed) {
        this.rng = new Random(seed);
    }

    public static synchronized void initOnce() throws Exception {
        if (initialized) return;

        HeadlessMain main = new HeadlessMain(new ItchControl());
        HeadlessApplicationConfiguration cfg = new HeadlessApplicationConfiguration();
        app = new HeadlessApplication(main, cfg);

        GL20 dummyGl = (GL20) Proxy.newProxyInstance(
                GL20.class.getClassLoader(),
                new Class<?>[] { GL20.class },
                (proxy, method, methodArgs) -> {
                    Class<?> rt = method.getReturnType();
                    if (rt == int.class) return 1;
                    if (rt == boolean.class) return false;
                    if (rt == float.class) return 0f;
                    return null;
                });
        Gdx.gl = dummyGl;
        Gdx.gl20 = dummyGl;

        initDummyAtlases();
        Bullet.init();
        BulletStuff.cam = new PerspectiveCamera(67, 800, 600);
        Colours.init();
        Draw.setup();
        TextWriter.setup();
        KUtils.init();
        HeroTypeLib.init();
        MonsterTypeLib.init();
        ItemLib.init();
        ModifierLib.init();
        AbilityUtils.init();
        PipeUtils.init();
        BattleTestUtils.init();
        Mode.init();
        Method setupJson = Main.class.getDeclaredMethod("setupJson");
        setupJson.setAccessible(true);
        setupJson.invoke(main);
        main.masterStats.init();
        main.masterStats.getUnlockManager().unlockAll();
        OptionLib.AUTO_FLEE.setValue(true, false);

        initialized = true;
    }

    public static void shutdown() {
        if (app != null) {
            app.exit();
            app = null;
        }
    }

    private static TextureData dummyTextureData(final Pixmap dummyPixmap) {
        return new TextureData() {
            @Override public TextureDataType getType() { return TextureDataType.Custom; }
            @Override public boolean isPrepared() { return true; }
            @Override public void prepare() {}
            @Override public Pixmap consumePixmap() { return dummyPixmap; }
            @Override public boolean disposePixmap() { return false; }
            @Override public void consumeCustomData(int target) {}
            @Override public int getWidth() { return dummyPixmap.getWidth(); }
            @Override public int getHeight() { return dummyPixmap.getHeight(); }
            @Override public Pixmap.Format getFormat() { return Pixmap.Format.RGBA8888; }
            @Override public boolean useMipMaps() { return false; }
            @Override public boolean isManaged() { return false; }
        };
    }

    private static TextureAtlas buildHeadlessAtlas(String atlasPath, Texture dummyTex,
            TextureAtlas.AtlasRegion fallback, Unsafe unsafe) throws Exception {
        FileHandle fh = Gdx.files.absolute(atlasPath);
        TextureAtlas.TextureAtlasData data = new TextureAtlas.TextureAtlasData(fh, fh.parent(), false);
        Array<TextureAtlas.AtlasRegion> regions = new Array<>();
        for (TextureAtlas.TextureAtlasData.Region r : data.getRegions()) {
            TextureAtlas.AtlasRegion ar =
                    (TextureAtlas.AtlasRegion) unsafe.allocateInstance(TextureAtlas.AtlasRegion.class);
            ar.setTexture(dummyTex);
            ar.name = r.name;
            ar.index = r.index;
            ar.packedWidth = Math.max(1, r.width);
            ar.packedHeight = Math.max(1, r.height);
            ar.originalWidth = Math.max(1, r.originalWidth);
            ar.originalHeight = Math.max(1, r.originalHeight);
            ar.offsetX = r.offsetX;
            ar.offsetY = r.offsetY;
            regions.add(ar);
        }

        TextureAtlas atlas = new TextureAtlas() {
            @Override
            public AtlasRegion findRegion(String name) {
                AtlasRegion found = super.findRegion(name);
                return found != null ? found : fallback;
            }
        };
        Field regionsField = TextureAtlas.class.getDeclaredField("regions");
        regionsField.setAccessible(true);
        regionsField.set(atlas, regions);
        return atlas;
    }

    private static void initDummyAtlases() throws Exception {
        Field f = Unsafe.class.getDeclaredField("theUnsafe");
        f.setAccessible(true);
        Unsafe unsafe = (Unsafe) f.get(null);

        Pixmap dummyPixmap = new Pixmap(256, 256, Pixmap.Format.RGBA8888);
        Texture dummyTex = (Texture) unsafe.allocateInstance(Texture.class);
        Field dataField = Texture.class.getDeclaredField("data");
        dataField.setAccessible(true);
        dataField.set(dummyTex, dummyTextureData(dummyPixmap));

        TextureAtlas.AtlasRegion fallback =
                (TextureAtlas.AtlasRegion) unsafe.allocateInstance(TextureAtlas.AtlasRegion.class);
        fallback.setTexture(dummyTex);
        fallback.name = "fallback";
        fallback.packedWidth = 16;
        fallback.packedHeight = 16;
        fallback.originalWidth = 16;
        fallback.originalHeight = 16;

        String gameDir = System.getenv("SND_GAME_DIR");
        if (gameDir == null || gameDir.isEmpty()) gameDir = "/home/thecatist/thecatist/snd";
        Main.atlas = buildHeadlessAtlas(new java.io.File(gameDir, "2d/atlas_image.atlas").getAbsolutePath(), dummyTex, fallback, unsafe);
        Main.atlas_big = buildHeadlessAtlas(new java.io.File(gameDir, "2dBig/atlas_image.atlas").getAbsolutePath(), dummyTex, fallback, unsafe);
        Main.atlas_3d = Main.atlas;
    }

    public void startClassicRun(int difficultyIdx) {
        this.pendingDecisions.clear();
        this.runEnded = false;
        this.runVictory = false;
        ContextConfig cfg = Mode.CLASSIC.getConfigs().get(difficultyIdx);
        this.ctx = cfg.makeContext();
        startCurrentLevelBattle();
    }

    public void startClassicRun(int difficultyIdx, PartyLayoutType layout) {
        this.pendingDecisions.clear();
        this.runEnded = false;
        this.runVictory = false;
        ContextConfig cfg = Mode.CLASSIC.getConfigs().get(difficultyIdx);
        Party party = Party.generate(0, HeroGenType.Normal, layout, new ArrayList<>());
        this.ctx = cfg.makeContext(null, party);
        startCurrentLevelBattle();
    }

    public void startClassicRunWithPhases(int difficultyIdx, PartyLayoutType layout) {
        this.pendingDecisions.clear();
        this.usedHeroesThisTurn.clear();
        this.lastCantripEvents.clear();
        this.runEnded = false;
        this.runVictory = false;
        this.fl = null;
        ContextConfig cfg = Mode.CLASSIC.getConfigs().get(difficultyIdx);
        Party party = Party.generate(0, HeroGenType.Normal, layout, new ArrayList<>());
        this.ctx = cfg.makeContext(null, party);
        List<Phase> initPhases = new ArrayList<>();
        this.ctx.addPhasesFromCurrentLevel(initPhases);
        for (Phase p : initPhases) {
            collectDecisionPhases(p);
        }
        if (this.pendingDecisions.isEmpty()) {
            startCurrentLevelBattle();
        }
    }

    public void startCurriculumRun(int difficultyIdx, PartyLayoutType layout, int startLevel, long seed) {
        if (startLevel < 1 || startLevel % 4 != 3) {
            throw new IllegalArgumentException("curriculum start level must be 4n-1");
        }
        this.pendingDecisions.clear();
        this.usedHeroesThisTurn.clear();
        this.lastCantripEvents.clear();
        this.runEnded = false;
        this.runVictory = false;
        this.fl = null;

        Party party = Party.generate(0, HeroGenType.Normal, layout, new ArrayList<>());
        this.ctx = Mode.CLASSIC.getConfigs().get(difficultyIdx).makeContext(null, party);

        // Resolve initial difficulty blessing/curse phases on level 1 before scripting ahead.
        List<Phase> initPhases = new ArrayList<>();
        this.ctx.addPhasesFromCurrentLevel(initPhases);
        for (Phase p : initPhases) {
            collectDecisionPhases(p);
        }
        int initGuard = 0;
        while (!pendingDecisions.isEmpty() && initGuard++ < 32) {
            Choosable chosen = stepDecisionRaw(0);
            if (chosen instanceof Item) {
                autoEquipBestHero((Item) chosen);
            }
        }

        // Script wins before the requested pair to build a legal campaign state.
        // Their actions and outcomes are excluded from the policy trajectory.
        while (ctx.getCurrentLevelNumber() < startLevel) {
            Phase next = ctx.onWinLevel();
            if (next instanceof RunEndPhase) {
                throw new IllegalArgumentException("curriculum start level exceeds run length");
            }
            List<Phase> levelPhases = new ArrayList<>();
            ctx.addPhasesFromCurrentLevel(levelPhases);
            for (Phase phase : levelPhases) {
                collectDecisionPhases(phase);
            }
            // 到达起始关时，该关的战前升级/物品/事件/配装必须由策略亲自决定。
            if (ctx.getCurrentLevelNumber() >= startLevel) {
                break;
            }
            int guard = 0;
            while (!pendingDecisions.isEmpty() && guard++ < 32) {
                Choosable chosen = stepDecisionRaw(0);
                if (chosen instanceof Item) {
                    autoEquipBestHero((Item) chosen);
                }
            }
        }
        if (pendingDecisions.isEmpty()) {
            startCurrentLevelBattle();
        }
    }

    public void loadFromContext(DungeonContext loadedCtx) {
        this.pendingDecisions.clear();
        this.usedHeroesThisTurn.clear();
        this.lastCantripEvents.clear();
        this.runEnded = false;
        this.runVictory = false;
        this.fl = null;
        this.ctx = loadedCtx;
    }

    public void startCurrentLevelBattle() {
        List<Hero> heroes = ctx.getParty().getHeroes();
        List<Monster> monsters = new ArrayList<>();
        for (MonsterType mt : ctx.getCurrentLevel().getMonsterList()) {
            monsters.add(mt.makeEnt());
        }
        this.fl = new FightLog(ctx);
        this.fl.registerStatUpdate(ctx.getStatsManager());
        this.fl.resetForNewFight();
        this.fl.setup(heroes, monsters);
        this.fl.maybeStart();
        this.fl.instantCatchup();
        beginTurn();
    }

    private void instantSetSide(Ent ent, int sideIdx) {
        EntDie die = ent.getDie();
        die.setSide(sideIdx);
        die.setState(Die.DieState.Stopped);
        triggerCantripIfApplicable(ent);
        applyAutoLockIfNeeded(ent);
    }

    /**
     * Mirrors Hero.stoppedGameplayImplications() + Hero.activateCantrip(FightLog)
     * without depending on DungeonScreen.get() (which is null in headless mode).
     */
    private void triggerCantripIfApplicable(Ent ent) {
        if (!(ent instanceof Hero) || isBattleOver()) return;
        Snapshot present = getPresent();
        EntState hs = present.getState(ent);
        if (hs == null || hs.isDead()) return;

        DieTargetable dt = ent.getDie().getTargetable();
        if (dt == null) return;
        Eff eff = dt.getDerivedEffects(present);
        if (eff == null || !eff.hasKeyword(Keyword.戏法)) return;
        if (eff.getType() == EffType.Resurrect) return;
        if (eff.getType() == EffType.召唤
                && EntTypeUtils.byName(eff.getSummonType()) instanceof HeroType) {
            return;
        }

        boolean usable;
        if (eff.getTargetingType() == TargetingType.Untargeted) {
            usable = !eff.isUnusableBecauseNerfed() && eff.canBeUsedUntargeted(present);
        } else {
            usable = !TargetingManager.getValidTargets(present, dt, true).isEmpty();
        }
        usable |= (eff.getValue() > 0 && eff.getType() == EffType.魔力);
        if (!usable) return;

        DieCommand dc = new DieCommand(dt, null);
        dc.setUsesDie(false);
        if (eff.needsTarget()) {
            List<Ent> targets = TargetingManager.getRecommendedTargets(present, dt, true);
            if (targets.isEmpty()) {
                targets = TargetingManager.getValidTargets(present, dt, true);
            }
            if (targets.isEmpty()) return;
            dc.target = targets.get(rng.nextInt(targets.size()));
        } else if (!eff.canBeUsedUntargeted(present)) {
            return;
        }
        fl.addCommand(dc, false);
        fl.instantCatchup();
        String effDesc = eff.describe();
        if (effDesc == null || effDesc.isEmpty()) {
            effDesc = eff.getType() + "(" + eff.getValue() + ")";
        }
        String msg = ent.getName(true) + ": " + effDesc
                + (dc.target != null ? " -> " + dc.target.getName(true) : "");
        lastCantripEvents.add(msg);
    }

    private void applyAutoLockIfNeeded(Ent ent) {
        if (!(ent instanceof Hero)) return;
        Snapshot present = getPresent();
        EntState hs = present.getState(ent);
        if (hs == null || hs.isDead()) return;
        Eff eff = hs.getCurrentSideState() != null ? hs.getCurrentSideState().getCalculatedEffect() : null;
        if (hs.isAutoLock() || (hs.isAutoLockLite() && eff != null && eff.getType() == EffType.空白 && !present.hasAnyLockRestrictions())) {
            ent.getDie().setState(Die.DieState.Locked);
        }
    }

    public List<String> getLastCantripEvents() {
        return lastCantripEvents;
    }

    public void beginTurn() {
        usedHeroesThisTurn.clear();
        lastCantripEvents.clear();

        Snapshot present = getPresent();
        int r = present.getRolls();
        rerollsRemaining = (present.getTurn() <= 1 && r <= 0) ? present.getMaxRolls() : Math.max(0, r);
        // 1. Roll monsters & enqueue their intents
        for (EntState ms : present.getAliveMonsterStates()) {
            Ent m = ms.getEnt();
            instantSetSide(m, rng.nextInt(6));
            DieTargetable dt = m.getDie().getTargetable();
            if (dt != null && dt.isUsable(present)) {
                List<Ent> valid = TargetingManager.getValidTargets(present, dt, false);
                Ent target = valid.isEmpty() ? null : valid.get(rng.nextInt(valid.size()));
                fl.addCommand(dt, target, true);
            }
        }
        fl.instantCatchup();

        // 2. Initial roll for all alive heroes (unlocked)
        present = getPresent();
        for (EntState hs : present.getAliveHeroStates()) {
            instantSetSide(hs.getEnt(), rng.nextInt(6));
        }
    }

    public boolean rerollHeroes(boolean[] lockMask) {
        if (rerollsRemaining <= 0) return false;
        rerollsRemaining--;
        lastCantripEvents.clear();
        List<EntState> heroes = getPresent().getStates(true, null);
        for (int i = 0; i < heroes.size(); i++) {
            EntState hs = heroes.get(i);
            if (hs.isDead()) continue;
            boolean locked = (lockMask != null && i < lockMask.length && lockMask[i]) || hs.isAutoLock();
            EntDie die = hs.getEnt().getDie();
            if (locked) {
                die.setState(Die.DieState.Locked);
            } else {
                instantSetSide(hs.getEnt(), rng.nextInt(6));
            }
        }
        return true;
    }

    public List<LegalAction> getLegalActions() {
        List<LegalAction> actions = new ArrayList<>();
        Snapshot present = getPresent();

        // Hero die actions (use Snapshot hs.isUsed() so Recharge/Resurrect/Tactic stay accurate)
        for (EntState hs : present.getAliveHeroStates()) {
            Hero h = (Hero) hs.getEnt();
            if (hs.isUsed()) continue;
            DieTargetable dt = h.getDie().getTargetable();
            if (dt == null || !dt.isUsable(present)) continue;
            Eff eff = dt.getDerivedEffects(present);
            if (eff.getType() == EffType.空白) continue;
            if (!eff.needsTarget()) {
                actions.add(new LegalAction(LegalAction.Kind.USE_DIE, dt, null));
            } else {
                List<Ent> targets = new java.util.ArrayList<>(new java.util.LinkedHashSet<>(
                        TargetingManager.getValidTargets(present, dt, true)));
                for (Ent tgt : targets) {
                    actions.add(new LegalAction(LegalAction.Kind.USE_DIE, dt, tgt));
                }
            }
        }

        // Available spells / abilities
        List<TP<Ability, Boolean>> abilities = SpellUtils.getAvailableSpells(present);
        for (TP<Ability, Boolean> tp : abilities) {
            Ability ab = tp.a;
            if (!ab.isUsable(present) || !present.isAbilityAvailable(ab)) continue;
            if (ab instanceof Spell) {
                Spell sp = (Spell) ab;
                if (!sp.canCast(present) || present.getTotalMana() < present.getAbilityCost(sp)) continue;
            }
            Eff eff = ab.getDerivedEffects(present);
            if (!eff.needsTarget()) {
                actions.add(new LegalAction(LegalAction.Kind.CAST_ABILITY, ab, null));
            } else {
                List<Ent> targets = new java.util.ArrayList<>(new java.util.LinkedHashSet<>(
                        TargetingManager.getValidTargets(present, ab, true)));
                for (Ent tgt : targets) {
                    actions.add(new LegalAction(LegalAction.Kind.CAST_ABILITY, ab, tgt));
                }
            }
        }

        actions.add(new LegalAction(LegalAction.Kind.END_TURN, null, null));
        return actions;
    }

    public boolean stepAction(LegalAction action) {
        if (action.kind == LegalAction.Kind.END_TURN) {
            endPlayerTurn();
            return true;
        }
        if (action.kind == LegalAction.Kind.USE_DIE) {
            Hero h = (Hero) action.targetable.getSource();
            usedHeroesThisTurn.add(h);
        } else if (action.kind == LegalAction.Kind.CAST_ABILITY && action.targetable instanceof Tactic) {
            Tactic tac = (Tactic) action.targetable;
            Snapshot snap = getPresent();
            List<Integer> consumed = tac.getUsedHeroIndices(snap);
            if (consumed != null) {
                List<Hero> heroes = ctx.getParty().getHeroes();
                for (int idx : consumed) {
                    if (idx >= 0 && idx < heroes.size()) {
                        usedHeroesThisTurn.add(heroes.get(idx));
                    }
                }
            }
        }
        fl.addCommand(action.targetable, action.target, false);
        fl.instantCatchup();
        fl.checkEnd();
        if (isBattleOver()) {
            ctx.getStatsManager().endOfFight(fl.makeSnapshot(), isVictory());
            return false;
        }
        return true;
    }

    /**
     * Resolve the queued enemy commands and reset the snapshot for the next turn
     * WITHOUT rolling next-turn dice. Returns true when the caller should call
     * {@link #beginTurn()} to start the next turn.
     */
    public boolean resolveEnemyTurnAndReset() {
        fl.enemyTurn();
        fl.instantCatchup();
        if (isBattleOver()) {
            ctx.getStatsManager().endOfFight(fl.makeSnapshot(), isVictory());
            return false;
        }
        fl.resetTurn(true);
        fl.instantCatchup();
        if (isBattleOver()) {
            ctx.getStatsManager().endOfFight(fl.makeSnapshot(), isVictory());
            return false;
        }
        return true;
    }

    public void endPlayerTurn() {
        if (resolveEnemyTurnAndReset()) {
            beginTurn();
        }
    }

    /** Serializable mid-battle controller state used for deterministic turn simulation. */
    public static class StateSnapshot {
        public final String saveStr;
        public final int rerollsRemaining;
        public final boolean runEnded;
        public final boolean runVictory;
        public final List<Integer> usedHeroIndices;
        public final List<String> lastCantripEvents;

        public StateSnapshot(
                String saveStr,
                int rerollsRemaining,
                boolean runEnded,
                boolean runVictory,
                List<Integer> usedHeroIndices,
                List<String> lastCantripEvents
        ) {
            this.saveStr = saveStr;
            this.rerollsRemaining = rerollsRemaining;
            this.runEnded = runEnded;
            this.runVictory = runVictory;
            this.usedHeroIndices = usedHeroIndices;
            this.lastCantripEvents = lastCantripEvents;
        }
    }

    public StateSnapshot snapshotState() {
        String saveStr = "";
        try {
            SaveState ss = new SaveState(
                    ctx,
                    fl.serialiseCommands(),
                    fl.serialiseSides(),
                    new ArrayList<>()
            );
            saveStr = ss.getSaveString();
        } catch (Exception e) {
            throw new RuntimeException("snapshotState failed", e);
        }
        List<Integer> usedIdx = new ArrayList<>();
        if (ctx != null && ctx.getParty() != null) {
            List<Hero> heroes = ctx.getParty().getHeroes();
            for (Hero h : usedHeroesThisTurn) {
                int idx = heroes.indexOf(h);
                if (idx >= 0) usedIdx.add(idx);
            }
        }
        return new StateSnapshot(
                saveStr,
                rerollsRemaining,
                runEnded,
                runVictory,
                usedIdx,
                new ArrayList<>(lastCantripEvents)
        );
    }

    public void restoreState(StateSnapshot snap) {
        if (snap == null || snap.saveStr == null || snap.saveStr.isEmpty()) {
            throw new IllegalArgumentException("empty state snapshot");
        }
        SaveState ss = SaveState.loadRawString(snap.saveStr);
        if (ss == null || ss.dungeonContext == null) {
            throw new IllegalStateException("failed to restore snapshot context");
        }
        DungeonContext newCtx = ss.dungeonContext;
        FightLog newFl = ss.makeFightLog();
        newFl.instantCatchup();
        this.ctx = newCtx;
        this.fl = newFl;
        this.rerollsRemaining = snap.rerollsRemaining;
        this.runEnded = snap.runEnded;
        this.runVictory = snap.runVictory;
        this.pendingDecisions.clear();
        this.usedHeroesThisTurn.clear();
        if (newCtx != null && newCtx.getParty() != null && snap.usedHeroIndices != null) {
            List<Hero> heroes = newCtx.getParty().getHeroes();
            for (int idx : snap.usedHeroIndices) {
                if (idx >= 0 && idx < heroes.size()) {
                    this.usedHeroesThisTurn.add(heroes.get(idx));
                }
            }
        }
        this.lastCantripEvents.clear();
        if (snap.lastCantripEvents != null) {
            this.lastCantripEvents.addAll(snap.lastCantripEvents);
        }
    }

    public boolean isBattleOver() {
        Snapshot present = getPresent();
        return present.isEnd() || present.isVictory() || present.isLoss()
                || present.getAliveHeroStates().isEmpty()
                || present.getAliveMonsterStates().isEmpty();
    }

    public boolean isVictory() {
        Snapshot present = getPresent();
        return present.isVictory() || (!present.getAliveHeroStates().isEmpty() && present.getAliveMonsterStates().isEmpty());
    }

    public Snapshot getPresent() {
        return fl == null ? null : fl.getSnapshot(FightLog.Temporality.Present);
    }

    public Snapshot getFuture() {
        return fl == null ? null : fl.getSnapshot(FightLog.Temporality.Future);
    }

    public DungeonContext getContext() {
        return ctx;
    }

    public FightLog getFightLog() {
        return fl;
    }

    public int getRerollsRemaining() {
        return rerollsRemaining;
    }

    public boolean isHeroUsedThisTurn(Hero h) {
        Snapshot present = getPresent();
        EntState hs = present != null ? present.getState(h) : null;
        return hs != null ? hs.isUsed() : usedHeroesThisTurn.contains(h);
    }

    // --- Modifier space (reserved for Unfair/Cursed stages; empty in Stage 1 Normal mode) ---

    public List<Modifier> getActiveModifiers() {
        return ctx.getCurrentModifiers();
    }

    public void addModifier(Modifier mod) {
        if (mod != null) {
            ctx.addModifier(mod);
        }
    }

    // --- Full 1-20 Run & Post-Battle Progression ---

    public boolean isRunEnded() {
        return runEnded;
    }

    public boolean isRunVictory() {
        return runVictory;
    }

    private void refreshCurrentDecision() {
        while (!pendingDecisions.isEmpty()) {
            PendingDecision pd = pendingDecisions.get(0);
            if (pd.kind == PendingDecision.Kind.ITEM_COMBINE && pd.rawPhase instanceof ItemCombinePhase) {
                ItemCombinePhase.CombineType ct = getCombineType((ItemCombinePhase) pd.rawPhase);
                if (ct == null || ctx == null || ctx.getParty() == null) {
                    pendingDecisions.remove(0);
                    continue;
                }
                List<Item> toLose = ct.getItemsToLose(new ArrayList<>(ctx.getParty().getItems()));
                if (toLose == null || toLose.isEmpty()) {
                    pendingDecisions.remove(0);
                    continue;
                }
                pd.combineToLose = new ArrayList<>(toLose);
                pd.combineReward = ct.getReward(toLose);
            }
            break;
        }
    }

    public boolean hasPendingChoices() {
        refreshCurrentDecision();
        return !pendingDecisions.isEmpty();
    }

    public PendingDecision getCurrentDecision() {
        refreshCurrentDecision();
        return pendingDecisions.isEmpty() ? null : pendingDecisions.get(0);
    }

    public List<Choosable> getPendingChoiceOptions() {
        PendingDecision pd = getCurrentDecision();
        if (pd == null) return new ArrayList<>();
        if (pd.rawPhase instanceof ChoicePhase) {
            List<Choosable> opts = ((ChoicePhase) pd.rawPhase).getOptions();
            return opts != null ? opts : new ArrayList<>();
        }
        return getTradePhaseGain(pd.rawPhase);
    }

    public List<Integer> getLegalDecisionActionCodes() {
        List<Integer> acts = new ArrayList<>();
        PendingDecision pd = getCurrentDecision();
        if (pd == null) return acts;
        if (pd.kind == PendingDecision.Kind.CHOICE && pd.rawPhase instanceof ChoicePhase) {
            ChoicePhase cp = (ChoicePhase) pd.rawPhase;
            List<Choosable> opts = cp.getOptions();
            if ("Optional".equals(pd.choiceStyle)) {
                acts.add(-10); // Accept entire optional offer
                acts.add(-11); // Decline optional offer
                return acts;
            }
            if (opts != null) {
                for (int i = 0; i < opts.size(); i++) {
                    if (pd.canPickOption(i, opts.get(i))) {
                        acts.add(i);
                    }
                }
            }
            if (pd.canConfirmNow()) {
                acts.add(-20); // Confirm valid multi-pick / PointBuy
            } else if (acts.isEmpty() && pd.chosenIndices.isEmpty()) {
                // Only if the raw phase itself was constructed with zero feasible options
                acts.add(-20);
            }
            return acts;
        }
        // Binary Accept / Decline event phases (Trade, Challenge, ItemCombine, PositionSwap, HeroChange)
        acts.add(-10); // Accept
        acts.add(-11); // Decline
        return acts;
    }

    public void chooseOption(int actionIdx) {
        Choosable chosen = stepDecisionRaw(actionIdx);
        if (chosen instanceof Item) {
            autoEquipBestHero((Item) chosen);
        }
        if (pendingDecisions.isEmpty() && !runEnded) {
            startCurrentLevelBattle();
        }
    }

    public Choosable chooseOptionRaw(int actionIdx) {
        return stepDecisionRaw(actionIdx);
    }

    public Choosable stepDecisionRaw(int actionIdx) {
        PendingDecision pd = getCurrentDecision();
        if (pd == null) return null;
        List<Integer> legalCodes = getLegalDecisionActionCodes();
        if (legalCodes.isEmpty()) {
            pendingDecisions.remove(0);
            return null;
        }
        int safePos = Math.max(0, Math.min(actionIdx, legalCodes.size() - 1));
        int code = legalCodes.get(safePos);

        if (pd.kind == PendingDecision.Kind.CHOICE && pd.rawPhase instanceof ChoicePhase) {
            ChoicePhase cp = (ChoicePhase) pd.rawPhase;
            List<Choosable> opts = cp.getOptions();
            if (opts == null || opts.isEmpty()) {
                pendingDecisions.remove(0);
                return null;
            }
            if ("Optional".equals(pd.choiceStyle)) {
                pendingDecisions.remove(0);
                if (code == -10) {
                    Choosable first = null;
                    for (int i = 0; i < opts.size(); i++) {
                        Choosable c = opts.get(i);
                        if (c != null && !isSkipChoosable(c)) {
                            c.onChoose(ctx, i);
                            if (first == null) first = c;
                        }
                    }
                    return first;
                } else {
                    for (Choosable c : opts) {
                        if (c != null) c.onReject(ctx);
                    }
                    return null;
                }
            }

            if (code >= 0 && code < opts.size()) {
                pd.chosenIndices.add(code);
                int maxPicks = Math.max(1, pd.targetValue);
                boolean doneNow = ("Number".equals(pd.choiceStyle) && pd.chosenIndices.size() >= maxPicks)
                        || ("UpToNumber".equals(pd.choiceStyle) && pd.chosenIndices.size() >= maxPicks);
                if (!doneNow && "PointBuy".equals(pd.choiceStyle)) {
                    // Check if no more options can be legally added
                    boolean anyMore = false;
                    for (int i = 0; i < opts.size(); i++) {
                        if (pd.canPickOption(i, opts.get(i))) {
                            anyMore = true;
                            break;
                        }
                    }
                    if (!anyMore && pd.canConfirmNow()) {
                        doneNow = true;
                    }
                }
                if (!doneNow) {
                    return null; // Stay in current PendingDecision for next pick
                }
            }

            // Finalize ChoicePhase picks
            pendingDecisions.remove(0);
            Choosable lastChosen = null;
            for (int i = 0; i < opts.size(); i++) {
                Choosable c = opts.get(i);
                if (c == null) continue;
                if (pd.chosenIndices.contains(i)) {
                    c.onChoose(ctx, i);
                    lastChosen = c;
                } else {
                    c.onReject(ctx);
                }
            }
            return lastChosen;
        }

        // Event phases: code == -10 is Accept, code == -11 is Decline
        pendingDecisions.remove(0);
        boolean accept = (code == -10);
        executeEventPhase(pd, accept);
        return null;
    }

    @SuppressWarnings("unchecked")
    public static List<Choosable> getTradePhaseGain(Phase p) {
        if (!(p instanceof TradePhase)) return new ArrayList<>();
        try {
            Object v = TRADE_GAIN_FIELD.get(p);
            return (v instanceof List<?>) ? (List<Choosable>) v : new ArrayList<>();
        } catch (IllegalAccessException e) {
            throw new RuntimeException(e);
        }
    }

    public static ChallengeReward getChallengeReward(ChallengePhase cp) {
        if (cp == null) return null;
        try {
            return (ChallengeReward) CHALLENGE_REWARD_FIELD.get(cp);
        } catch (IllegalAccessException e) {
            throw new RuntimeException(e);
        }
    }

    public static ItemCombinePhase.CombineType getCombineType(ItemCombinePhase icp) {
        if (icp == null) return null;
        try {
            return (ItemCombinePhase.CombineType) COMBINE_TYPE_FIELD.get(icp);
        } catch (IllegalAccessException e) {
            throw new RuntimeException(e);
        }
    }

    public static int[] getPositionSwapIndices(PositionSwapPhase psp) {
        if (psp == null) return new int[]{-1, -1};
        try {
            return new int[]{SWAP_A_FIELD.getInt(psp), SWAP_B_FIELD.getInt(psp)};
        } catch (IllegalAccessException e) {
            throw new RuntimeException(e);
        }
    }

    public static int getHeroChangeIndex(HeroChangePhase hcp) {
        if (hcp == null) return -1;
        try {
            return HERO_CHANGE_INDEX_FIELD.getInt(hcp);
        } catch (IllegalAccessException e) {
            throw new RuntimeException(e);
        }
    }

    public static HeroChangePhase.HeroRerollType getHeroChangeType(HeroChangePhase hcp) {
        if (hcp == null) return null;
        try {
            return (HeroChangePhase.HeroRerollType) HERO_CHANGE_TYPE_FIELD.get(hcp);
        } catch (IllegalAccessException e) {
            throw new RuntimeException(e);
        }
    }

    private void executeEventPhase(PendingDecision pd, boolean accept) {
        if (ctx == null || pd == null) return;
        switch (pd.kind) {
            case TRADE: {
                List<Choosable> gain = getTradePhaseGain(pd.rawPhase);
                if (accept && !gain.isEmpty()) {
                    ChoosableUtils.checkedOnChoose(gain, ctx, "trade");
                }
                break;
            }
            case CHALLENGE: {
                ChallengePhase cp = (ChallengePhase) pd.rawPhase;
                ChallengeType ct = cp.getChallengeType();
                ChallengeReward cr = getChallengeReward(cp);
                if (accept) {
                    if (fl != null) {
                        if (ct != null) ct.activate(fl);
                        if (cr != null) cr.activate(fl);
                    } else {
                        if (ct != null && ctx.getCurrentLevel() != null) {
                            List<MonsterType> extra = ct.getMonsterTypes();
                            if (extra != null) {
                                ctx.getCurrentLevel().getMonsterList().addAll(extra);
                            }
                        }
                        if (cr != null && cr.getRewards() != null) {
                            ChoosableUtils.checkedOnChoose(cr.getRewards(), ctx, "trying to fight reward");
                            ctx.setCheckedItems(false);
                        }
                    }
                    if (ctx.getStatsManager() != null) {
                        ctx.getStatsManager().onChallenge(true);
                    }
                } else {
                    if (fl != null && cr != null) {
                        cr.reject(fl);
                    } else if (cr != null && cr.getRewards() != null) {
                        for (Choosable c : cr.getRewards()) {
                            if (c != null) c.onReject(ctx);
                        }
                    }
                    if (ctx.getStatsManager() != null) {
                        ctx.getStatsManager().onChallenge(false);
                    }
                }
                break;
            }
            case ITEM_COMBINE: {
                if (!accept || ctx.getParty() == null) break;
                List<Item> toLose = pd.combineToLose;
                Choosable reward = pd.combineReward;
                if (toLose == null || toLose.isEmpty()) break;
                for (Item lost : toLose) {
                    ctx.getParty().discardItem(lost);
                }
                if (reward != null) {
                    reward.onChoose(ctx, 0);
                }
                break;
            }
            case POSITION_SWAP: {
                if (!accept || ctx.getParty() == null) break;
                int[] ab = getPositionSwapIndices((PositionSwapPhase) pd.rawPhase);
                int n = ctx.getParty().getHeroes().size();
                if (ab[0] >= 0 && ab[0] < n && ab[1] >= 0 && ab[1] < n && ab[0] != ab[1]) {
                    ctx.getParty().swapHeroes(ctx, ab[0], ab[1]);
                    if (fl != null) {
                        fl.resetDueToFiddling();
                    }
                }
                break;
            }
            case HERO_CHANGE: {
                if (!accept || ctx.getParty() == null) break;
                HeroChangePhase hcp = (HeroChangePhase) pd.rawPhase;
                int hIdx = getHeroChangeIndex(hcp);
                List<Hero> heroes = ctx.getParty().getHeroes();
                if (hIdx >= 0 && hIdx < heroes.size()) {
                    Hero h = heroes.get(hIdx);
                    HeroChangePhase.HeroRerollType rType = getHeroChangeType(hcp);
                    HeroType newType;
                    if (rType == HeroChangePhase.HeroRerollType.GENERATED) {
                        newType = com.tann.dice.gameplay.content.gen.pipe.entity.hero.generate.PipeHeroGenerated.generate(
                                h.getHeroCol(), h.getLevel());
                    } else {
                        List<HeroType> cands = new ArrayList<>(
                                com.tann.dice.gameplay.content.ent.type.lib.HeroTypeUtils.getFilteredTypes(
                                        h.getHeroCol(), h.getLevel(), false));
                        com.tann.dice.gameplay.content.ent.type.lib.HeroTypeUtils.globalAffect(
                                cands, ctx.getModifierGlobalsIncludingLinked(), h.getHeroCol(), h.getLevel());
                        @SuppressWarnings("unchecked")
                        List<HeroType> picked = com.tann.dice.util.Tann.getSelectiveRandom(
                                cands,
                                1,
                                com.tann.dice.gameplay.content.gen.pipe.entity.hero.PipeHero.getMissingno(),
                                new ArrayList<>(),
                                java.util.Collections.singletonList(h.getHeroType()));
                        if (picked != null && !picked.isEmpty()) {
                            newType = picked.get(0);
                        } else {
                            newType = com.tann.dice.gameplay.content.gen.pipe.entity.hero.generate.PipeHeroGenerated.generate(
                                    h.getHeroCol(), h.getLevel() + 1);
                        }
                    }
                    if (newType != null && !newType.isMissingno()) {
                        String oldName = h.getName(true);
                        h.levelUpTo(newType, ctx);
                        LevelEndPhase.unequipHero(ctx.getParty(), h, oldName);
                        h.getBlankState();
                    }
                }
                break;
            }
            default:
                break;
        }
    }

    public void equipItemToSlot(Hero hero, Item item, int slot) {
        if (hero != null && item != null && item.canEquip(hero)) {
            hero.addItem(item, slot);
            ctx.getParty().removeItem(item);
        }
    }

    public void finishPendingChoicesIfEmpty() {
        if (pendingDecisions.isEmpty() && !runEnded) {
            startCurrentLevelBattle();
        }
    }

    /**
     * Optimizes equipment across all heroes and unequipped bag items until no single
     * equip/replace move increases total evaluated die-face utility.
     */
    public void optimizePartyEquipment() {
        if (ctx == null || ctx.getParty() == null) return;
        List<Item> forced = ctx.getParty().getForcedItems();
        List<Hero> heroes = ctx.getParty().getHeroes();

        // Collect all non-forced equipped items back into bag, then greedily assign best (hero, slot, item)
        for (Hero h : heroes) {
            List<Item> equipped = new ArrayList<>(h.getItems());
            for (Item it : equipped) {
                if (forced != null && forced.contains(it)) continue;
                h.removeItem(it);
                ctx.getParty().addItem(it);
            }
            h.getBlankState();
        }

        // Greedy assignment: repeatedly pick the (item, hero, slot) with maximum positive delta
        for (int iter = 0; iter < 32; iter++) {
            List<Item> bag = new ArrayList<>(ctx.getParty().getItems(false));
            if (bag.isEmpty()) break;

            Item bestItem = null;
            Hero bestHero = null;
            int bestSlot = -1;
            float bestDelta = 1e-4f;

            for (Item it : bag) {
                if (it == null) continue;
                for (Hero h : heroes) {
                    if (!it.canEquip(h)) continue;
                    int slots = h.getNumberItemSlots();
                    if (slots <= 0) continue;
                    List<Item> cur = h.getItems();
                    if (cur.size() >= slots) continue;
                    float before = evaluateHeroSidesValue(h);
                    int slot = cur.size();
                    h.addItem(it, slot);
                    h.getBlankState();
                    float after = evaluateHeroSidesValue(h);
                    h.removeItem(it);
                    h.getBlankState();

                    float delta = after - before;
                    if (Math.abs(delta) < 1e-5f && it.hasTier()) {
                        delta += 0.1f * it.getTier();
                    }
                    if (delta > bestDelta) {
                        bestDelta = delta;
                        bestItem = it;
                        bestHero = h;
                        bestSlot = slot;
                    }
                }
            }

            if (bestItem == null || bestHero == null) break;
            bestHero.addItem(bestItem, bestSlot);
            bestHero.getBlankState();
            ctx.getParty().removeItem(bestItem);
        }

        // Permute non-forced items per hero to find the best sequential trigger order
        for (Hero h : heroes) {
            optimizeHeroItemOrder(h, forced);
        }
    }

    public void refreshBattleSnapshots() {
        if (fl != null) {
            fl.somethingChangedAllSnapshots();
            fl.recalculateToFuture();
        }
    }

    public static class LoadoutSnapshot {
        public final List<List<Item>> heroItems;
        public final List<Item> bagItems;

        public LoadoutSnapshot(List<List<Item>> heroItems, List<Item> bagItems) {
            this.heroItems = heroItems;
            this.bagItems = bagItems;
        }
    }

    public LoadoutSnapshot captureLoadout() {
        List<Hero> heroes = ctx.getParty().getHeroes();
        List<List<Item>> hItems = new ArrayList<>(heroes.size());
        for (Hero h : heroes) {
            hItems.add(new ArrayList<>(h.getItems()));
        }
        List<Item> bag = new ArrayList<>(ctx.getParty().getItems(false));
        return new LoadoutSnapshot(hItems, bag);
    }

    public void applyLoadout(LoadoutSnapshot snap) {
        if (snap == null || ctx == null || ctx.getParty() == null) return;
        List<Hero> heroes = ctx.getParty().getHeroes();
        List<Item> forced = ctx.getParty().getForcedItems();
        // Clear non-forced items from heroes
        for (Hero h : heroes) {
            for (Item it : new ArrayList<>(h.getItems())) {
                if (forced != null && forced.contains(it)) continue;
                h.removeItem(it);
            }
        }
        ctx.getParty().clearBagItems();
        for (Item it : snap.bagItems) {
            ctx.getParty().addItem(it);
        }
        for (int i = 0; i < Math.min(heroes.size(), snap.heroItems.size()); i++) {
            Hero h = heroes.get(i);
            for (Item it : snap.heroItems.get(i)) {
                if (forced != null && forced.contains(it)) continue;
                if (it.canEquip(h) && h.getItems().size() < h.getNumberItemSlots()) {
                    h.addItem(it, h.getItems().size());
                }
            }
            h.getBlankState();
        }
    }

    /**
     * Generates up to {@code maxCandidates} distinct party loadouts for Scheme 2 Value Reranking:
     * Candidate 0 is the static heuristic optimum; remaining candidates explore equipping
     * unequipped bag items (e.g. Memory/Balisong/Spellbook) or swapping items across heroes.
     */
    public List<LoadoutSnapshot> generateCandidateLoadouts(int maxCandidates) {
        List<LoadoutSnapshot> cands = new ArrayList<>();
        if (ctx == null || ctx.getParty() == null) return cands;

        optimizePartyEquipment();
        LoadoutSnapshot base = captureLoadout();
        cands.add(base);

        List<Hero> heroes = ctx.getParty().getHeroes();
        List<Item> forced = ctx.getParty().getForcedItems();
        Set<String> seenKeys = new HashSet<>();
        seenKeys.add(loadoutKey(base));

        // Try equipping each unequipped bag item onto an eligible hero (replacing last slot if full)
        for (Item bagItem : new ArrayList<>(base.bagItems)) {
            if (cands.size() >= maxCandidates) break;
            for (int hIdx = 0; hIdx < heroes.size(); hIdx++) {
                if (cands.size() >= maxCandidates) break;
                Hero h = heroes.get(hIdx);
                if (!bagItem.canEquip(h) || h.getNumberItemSlots() <= 0) continue;

                applyLoadout(base);
                List<Item> cur = h.getItems();
                if (cur.size() >= h.getNumberItemSlots()) {
                    Item toReplace = null;
                    for (int s = cur.size() - 1; s >= 0; s--) {
                        if (forced == null || !forced.contains(cur.get(s))) {
                            toReplace = cur.get(s);
                            break;
                        }
                    }
                    if (toReplace == null) continue;
                    h.removeItem(toReplace);
                    ctx.getParty().addItem(toReplace);
                }
                h.addItem(bagItem, h.getItems().size());
                ctx.getParty().removeItem(bagItem);
                optimizeHeroItemOrder(h, forced);

                LoadoutSnapshot cand = captureLoadout();
                String key = loadoutKey(cand);
                if (seenKeys.add(key)) {
                    cands.add(cand);
                }
            }
        }

        applyLoadout(base);
        return cands;
    }

    private String loadoutKey(LoadoutSnapshot snap) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < snap.heroItems.size(); i++) {
            sb.append(i).append(':');
            for (Item it : snap.heroItems.get(i)) {
                sb.append(it.getName()).append(',');
            }
            sb.append(';');
        }
        return sb.toString();
    }

    private void optimizeHeroItemOrder(Hero h, List<Item> forced) {
        List<Item> all = new ArrayList<>(h.getItems());
        List<Item> movable = new ArrayList<>();
        for (Item it : all) {
            if (forced == null || !forced.contains(it)) {
                movable.add(it);
            }
        }
        if (movable.size() < 2 || movable.size() > 4) return;

        float bestScore = evaluateHeroSidesValue(h);
        List<Item> bestOrder = new ArrayList<>(movable);
        List<List<Item>> perms = new ArrayList<>();
        permuteItems(movable, 0, perms);

        for (List<Item> order : perms) {
            for (Item it : movable) h.removeItem(it);
            for (Item it : order) h.addItem(it, h.getItems().size());
            h.getBlankState();
            float score = evaluateHeroSidesValue(h);
            if (score > bestScore + 1e-5f) {
                bestScore = score;
                bestOrder = new ArrayList<>(order);
            }
        }
        for (Item it : movable) h.removeItem(it);
        for (Item it : bestOrder) h.addItem(it, h.getItems().size());
        h.getBlankState();
    }

    private void permuteItems(List<Item> items, int start, List<List<Item>> out) {
        if (start == items.size() - 1) {
            out.add(new ArrayList<>(items));
            return;
        }
        for (int i = start; i < items.size(); i++) {
            Item tmp = items.get(start);
            items.set(start, items.get(i));
            items.set(i, tmp);
            permuteItems(items, start + 1, out);
            items.set(i, items.get(start));
            items.set(start, tmp);
        }
    }

    private static final boolean SKIP_OPTIONAL_TWEAKS =
            !"0".equals(System.getenv("SND_SKIP_OPTIONAL_TWEAKS"));

    public static String extractChoiceStyle(ChoicePhase cp, int[] outVal) {
        if (outVal != null && outVal.length > 0) outVal[0] = 1;
        if (cp == null) return "Number";
        try {
            Object choiceType = CHOICE_TYPE_FIELD.get(cp);
            if (choiceType == null) return "Number";
            if (outVal != null && outVal.length > 0) {
                outVal[0] = CHOICE_VAL_FIELD.getInt(choiceType);
            }
            return String.valueOf(CHOICE_STYLE_FIELD.get(choiceType));
        } catch (IllegalAccessException e) {
            throw new RuntimeException(e);
        }
    }

    private static boolean isOptionalTweakChoice(ChoicePhase cp) {
        List<Choosable> opts = cp.getOptions();
        if (opts == null || opts.isEmpty()) return false;
        boolean hasModifier = false;
        for (Choosable c : opts) {
            if (c instanceof Modifier && !isSkipChoosable(c)) {
                hasModifier = true;
            } else if (!isSkipChoosable(c)) {
                return false;
            }
        }
        if (!hasModifier) return false;
        return "Optional".equals(extractChoiceStyle(cp, null));
    }

    /** Public entrypoint for deterministic unit testing of arbitrary Phase instances. */
    public void enqueueDecisionPhase(Phase p) {
        this.fl = null;
        collectDecisionPhases(p);
    }

    private void collectDecisionPhases(Phase p) {
        if (p == null) return;
        if (p instanceof ChoicePhase) {
            ChoicePhase cp = (ChoicePhase) p;
            if (cp.getOptions() != null && !cp.getOptions().isEmpty()) {
                if (SKIP_OPTIONAL_TWEAKS && isOptionalTweakChoice(cp)) {
                    for (Choosable c : cp.getOptions()) {
                        c.onReject(ctx);
                    }
                    return;
                }
                int[] v = new int[]{1};
                String cs = extractChoiceStyle(cp, v);
                pendingDecisions.add(new PendingDecision(PendingDecision.Kind.CHOICE, cp, cs, v[0]));
            }
            return;
        }
        if (p instanceof TradePhase) {
            List<Choosable> gain = getTradePhaseGain(p);
            if (!gain.isEmpty()) {
                pendingDecisions.add(new PendingDecision(PendingDecision.Kind.TRADE, p, "Optional", 1));
            }
            return;
        }
        if (p instanceof ChallengePhase) {
            pendingDecisions.add(new PendingDecision(PendingDecision.Kind.CHALLENGE, p, "Optional", 1));
            return;
        }
        if (p instanceof ItemCombinePhase) {
            ItemCombinePhase.CombineType ct = getCombineType((ItemCombinePhase) p);
            if (ct != null && ctx != null && ctx.getParty() != null) {
                List<Item> toLose = ct.getItemsToLose(new ArrayList<>(ctx.getParty().getItems()));
                if (toLose != null && !toLose.isEmpty()) {
                    Choosable reward = ct.getReward(toLose);
                    pendingDecisions.add(new PendingDecision(
                            PendingDecision.Kind.ITEM_COMBINE, p, "Optional", 1, new ArrayList<>(toLose), reward));
                }
            }
            return;
        }
        if (p instanceof PositionSwapPhase) {
            int[] ab = getPositionSwapIndices((PositionSwapPhase) p);
            if (ab[0] >= 0 && ab[1] >= 0 && ab[0] != ab[1]) {
                pendingDecisions.add(new PendingDecision(PendingDecision.Kind.POSITION_SWAP, p, "Optional", 1));
            }
            return;
        }
        if (p instanceof HeroChangePhase) {
            if (getHeroChangeIndex((HeroChangePhase) p) >= 0) {
                pendingDecisions.add(new PendingDecision(PendingDecision.Kind.HERO_CHANGE, p, "Optional", 1));
            }
            return;
        }
        if (p instanceof TransformPhase) {
            try {
                Method m = p.getClass().getDeclaredMethod("makePhase", DungeonContext.class);
                m.setAccessible(true);
                Phase generated = (Phase) m.invoke(p, ctx);
                if (generated != null && generated != p) {
                    collectDecisionPhases(generated);
                }
                return;
            } catch (Exception ignored) {
                // fallback to p.get(ctx)
            }
        }
        List<Phase> sub = p.get(ctx);
        if (sub != null && !sub.isEmpty()) {
            for (Phase sp : sub) {
                if (sp != null && sp != p) {
                    collectDecisionPhases(sp);
                }
            }
        }
    }

    public void advanceAfterBattle() {
        if (!isBattleOver()) return;
        if (!isVictory()) {
            runEnded = true;
            runVictory = false;
            return;
        }
        Phase next = ctx.onWinLevel();
        if (next instanceof RunEndPhase) {
            runEnded = true;
            runVictory = true;
            return;
        }
        this.fl = null;
        pendingDecisions.clear();
        List<Phase> levelPhases = new ArrayList<>();
        ctx.addPhasesFromCurrentLevel(levelPhases);
        for (Phase p : levelPhases) {
            collectDecisionPhases(p);
        }
        if (pendingDecisions.isEmpty()) {
            startCurrentLevelBattle();
        }
    }

    /**
     * Simulates upgrading {@code targetHero} to {@code newType} while preserving compatible equipped items,
     * returning the resulting post-upgrade EntState (zero side-effect on {@code targetHero}).
     */
    public EntState evaluateLevelupHeroState(Hero targetHero, HeroType newType, float[] outSideDelta, int[] outMaxHpDelta) {
        if (outSideDelta != null && outSideDelta.length > 0) outSideDelta[0] = 0f;
        if (outMaxHpDelta != null && outMaxHpDelta.length > 0) outMaxHpDelta[0] = 0;
        if (newType == null || newType.isMissingno()) return null;
        List<com.tann.dice.gameplay.trigger.global.Global> modGlobals =
                ctx != null ? ctx.getModifierGlobalsIncludingLinked() : new ArrayList<>();
        HeroType resolvedType = targetHero != null ? targetHero.transformLevelup(newType) : newType;
        if (resolvedType == null || resolvedType.isMissingno()) resolvedType = newType;
        Hero preview = resolvedType.makeEnt();
        if (targetHero != null) {
            for (Item it : targetHero.getItems()) {
                if (it != null && it.canEquip(preview) && preview.getItems().size() < preview.getNumberItemSlots()) {
                    preview.addItem(it, preview.getItems().size());
                }
            }
            preview.getBlankState();
        }
        EntState afterState = new EntState(preview, null, modGlobals);
        if (targetHero != null) {
            EntState beforeState = new EntState(targetHero, null, modGlobals);
            if (outMaxHpDelta != null && outMaxHpDelta.length > 0) {
                outMaxHpDelta[0] = afterState.getMaxHp() - beforeState.getMaxHp();
            }
            if (outSideDelta != null && outSideDelta.length > 0) {
                float beforeVal = evaluateHeroSidesValue(targetHero);
                float afterVal = 0f;
                for (EntSideState ss : afterState.getAllSideStates()) {
                    Eff eff = ss.getCalculatedEffect();
                    if (eff.getType() != EffType.空白) {
                        afterVal += EntSide.getValueFromEffect(eff, 1, preview.getEntType(), true);
                    }
                }
                outSideDelta[0] = afterVal - beforeVal;
            }
        } else if (outMaxHpDelta != null && outMaxHpDelta.length > 0) {
            outMaxHpDelta[0] = afterState.getMaxHp();
        }
        return afterState;
    }

    public float evaluateHeroSidesValue(Hero hero) {
        EntState fresh = new EntState(hero, null, ctx.getModifierGlobalsIncludingLinked());
        float total = 0f;
        for (EntSideState side : fresh.getAllSideStates()) {
            Eff eff = side.getCalculatedEffect();
            if (eff.getType() != EffType.空白) {
                total += EntSide.getValueFromEffect(eff, 1, hero.getEntType(), true);
            }
        }
        return total;
    }

    /**
     * Computes the die-face utility delta (after - before) if {@code item} is equipped on {@code hero}.
     * Used as an initial heuristic prior for item-equipping weights (zero side-effect on hero state).
     */
    public float evaluateItemEquipDelta(Hero hero, Item item) {
        if (hero == null || item == null || !item.canEquip(hero)) return Float.NEGATIVE_INFINITY;
        float before = evaluateHeroSidesValue(hero);
        List<Item> existing = new ArrayList<>(hero.getItems());
        int slots = hero.getNumberItemSlots();
        if (slots <= 0) return Float.NEGATIVE_INFINITY;

        Item replaced = null;
        int targetSlot = existing.size() < slots ? existing.size() : 0;
        if (targetSlot < existing.size()) {
            replaced = existing.get(targetSlot);
        }
        hero.addItem(item, targetSlot);
        hero.getBlankState();
        float after = evaluateHeroSidesValue(hero);

        // Restore original items
        hero.removeItem(item);
        if (replaced != null) {
            hero.addItem(replaced, targetSlot);
        }
        hero.getBlankState();

        float delta = after - before;
        if (Math.abs(delta) < 1e-5f && item.hasTier()) {
            delta += 0.1f * item.getTier();
        }
        return delta;
    }

    /**
     * Computes only the changed die sides and max-HP delta if {@code item} is equipped on {@code hero}
     * (zero side-effect on hero state). Unchanged side slots are left null to avoid signal dilution.
     */
    public Eff[] evaluateEquipChangedSides(Hero hero, Item item, int[] outMaxHpDelta) {
        Eff[] changed = new Eff[6];
        if (outMaxHpDelta != null && outMaxHpDelta.length > 0) outMaxHpDelta[0] = 0;
        if (hero == null || item == null || !item.canEquip(hero)) return changed;
        List<Item> existing = new ArrayList<>(hero.getItems());
        int slots = hero.getNumberItemSlots();
        if (slots <= 0) return changed;

        List<com.tann.dice.gameplay.trigger.global.Global> modGlobals = ctx != null ? ctx.getModifierGlobalsIncludingLinked() : new ArrayList<>();
        EntState beforeState = new EntState(hero, null, modGlobals);
        List<EntSideState> beforeSides = beforeState.getAllSideStates();
        int beforeHp = beforeState.getMaxHp();

        Item replaced = null;
        int targetSlot = existing.size() < slots ? existing.size() : 0;
        if (targetSlot < existing.size()) {
            replaced = existing.get(targetSlot);
        }
        hero.addItem(item, targetSlot);
        hero.getBlankState();
        EntState afterState = new EntState(hero, null, modGlobals);
        List<EntSideState> afterSides = afterState.getAllSideStates();
        int afterHp = afterState.getMaxHp();

        hero.removeItem(item);
        if (replaced != null) {
            hero.addItem(replaced, targetSlot);
        }
        hero.getBlankState();

        if (outMaxHpDelta != null && outMaxHpDelta.length > 0) {
            outMaxHpDelta[0] = afterHp - beforeHp;
        }
        int n = Math.min(6, Math.min(beforeSides.size(), afterSides.size()));
        for (int i = 0; i < n; i++) {
            Eff bEff = beforeSides.get(i).getCalculatedEffect();
            Eff aEff = afterSides.get(i).getCalculatedEffect();
            if (!effStructEquals(bEff, aEff)) {
                changed[i] = aEff;
            }
        }
        return changed;
    }

    private static boolean effStructEquals(Eff a, Eff b) {
        if (a == b) return true;
        if (a == null || b == null) return false;
        if (a.getType() != b.getType()) return false;
        if (a.getValue() != b.getValue()) return false;
        if (a.isFriendly() != b.isFriendly()) return false;
        if (a.getTargetingType() != b.getTargetingType()) return false;
        return a.getKeywords().equals(b.getKeywords());
    }

    public void autoEquipBestHero(Item item) {
        Hero bestHero = null;
        float bestScore = Float.NEGATIVE_INFINITY;
        for (Hero h : ctx.getParty().getHeroes()) {
            if (!item.canEquip(h)) continue;
            float score = evaluateItemEquipDelta(h, item);
            if (score > bestScore) {
                bestScore = score;
                bestHero = h;
            }
        }
        if (bestHero != null) {
            int slots = bestHero.getNumberItemSlots();
            int currentCount = bestHero.getItems().size();
            int slot = currentCount < slots ? currentCount : 0;
            bestHero.addItem(item, slot);
            ctx.getParty().removeItem(item);
        }
    }
}
