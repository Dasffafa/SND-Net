import com.badlogic.gdx.graphics.Color;
import com.badlogic.gdx.utils.JsonReader;
import com.badlogic.gdx.utils.JsonValue;
import com.tann.dice.gameplay.battleTest.Difficulty;
import com.tann.dice.gameplay.battleTest.Zone;
import com.tann.dice.gameplay.battleTest.template.BossTemplateLibrary;
import com.tann.dice.gameplay.content.ent.Ent;
import com.tann.dice.gameplay.content.ent.EntSize;
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.Monster;
import com.tann.dice.gameplay.content.ent.die.Die;
import com.tann.dice.gameplay.content.ent.die.side.EntSide;
import com.tann.dice.gameplay.content.ent.group.PartyLayoutType;
import com.tann.dice.gameplay.content.ent.type.EntType;
import com.tann.dice.gameplay.content.ent.type.HeroCol;
import com.tann.dice.gameplay.content.ent.type.HeroType;
import com.tann.dice.gameplay.content.ent.type.MonsterType;
import com.tann.dice.gameplay.content.ent.type.lib.HeroTypeLib;
import com.tann.dice.gameplay.content.item.Item;
import com.tann.dice.gameplay.content.item.ItemLib;
import com.tann.dice.gameplay.context.DungeonContext;
import com.tann.dice.gameplay.context.config.ContextConfig;
import com.tann.dice.gameplay.effect.eff.Eff;
import com.tann.dice.gameplay.effect.eff.EffType;
import com.tann.dice.gameplay.effect.eff.TargetingType;
import com.tann.dice.gameplay.effect.eff.conditionalBonus.ConditionalBonus;
import com.tann.dice.gameplay.effect.eff.conditionalBonus.ConditionalBonusType;
import com.tann.dice.gameplay.effect.eff.conditionalBonus.conditionalRequirement.ConditionalRequirement;
import com.tann.dice.gameplay.effect.eff.keyword.Keyword;
import com.tann.dice.gameplay.effect.eff.keyword.KeywordAllowType;
import com.tann.dice.gameplay.effect.targetable.Targetable;
import com.tann.dice.gameplay.effect.targetable.ability.Ability;
import com.tann.dice.gameplay.effect.targetable.ability.spell.Spell;
import com.tann.dice.gameplay.effect.targetable.ability.spell.SpellUtils;
import com.tann.dice.gameplay.effect.targetable.ability.tactic.Tactic;
import com.tann.dice.gameplay.effect.targetable.ability.tactic.TacticCost;
import com.tann.dice.gameplay.effect.targetable.ability.tactic.TacticCostType;
import com.tann.dice.gameplay.fightLog.EntSideState;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.FightLog;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.fightLog.command.Command;
import com.tann.dice.gameplay.fightLog.command.EndTurnCommand;
import com.tann.dice.gameplay.fightLog.command.TargetableCommand;
import com.tann.dice.gameplay.modifier.Modifier;
import com.tann.dice.gameplay.trigger.personal.Personal;
import com.tann.dice.gameplay.trigger.personal.affectSideModular.AffectSides;
import com.tann.dice.gameplay.trigger.personal.affectSideModular.condition.AffectSideCondition;
import com.tann.dice.gameplay.trigger.personal.affectSideModular.condition.SpecificSidesCondition;
import com.tann.dice.gameplay.trigger.personal.affectSideModular.condition.SpecificSidesType;
import com.tann.dice.gameplay.mode.Mode;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.Choosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.ChoosableType;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.special.AndChoosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.special.LevelupHeroChoosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.special.OrChoosable;
import java.lang.reflect.Field;
import com.tann.dice.gameplay.save.SaveState;
import com.tann.dice.gameplay.trigger.personal.Personal;
import com.tann.dice.util.tp.TP;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Headless Gym IPC server over stdin/stdout (NDJSON) for SND-Net.
 * Redirects System.out to System.err after capturing real stdout so libGDX/game logs never corrupt IPC.
 */
public class HeadlessGymServer {

    private static final int MAX_ACTIONS_PER_TURN = 64;
    private static final int MAX_TURNS_PER_BATTLE = 50;
    private static final float HP_PHI_COEF = 0.02f;
    private static final float DENSE_BATTLE_CAP = 0.05f;

    private HeadlessBattleController ctrl;
    private boolean rollingStoppedThisTurn = false;
    private int actionsThisTurn = 0;
    private int currentBattleLevel = -1;
    private int curriculumStartLevel = 0;
    private int curriculumTargetLevel = 0;

    // Per-battle reward tracking
    private float denseRewardThisBattle = 0f;
    private float remainingKillCap = 0f;
    private float prevPhi = 0f;
    private int prevFutureDeadCount = 0;
    private int prevSaveCheckTurn = -1;
    private final Set<Ent> rewardedDeadEnemies = new HashSet<>();
    private final Set<Ent> penalizedDeadHeroes = new HashSet<>();
    private final Map<Ent, Integer> prevHeroHp = new HashMap<>();
    private final Map<Ent, Integer> prevHeroIncoming = new HashMap<>();
    private final Map<Ent, Integer> prevMonsterHp = new HashMap<>();

    private List<HeadlessBattleController.LegalAction> cachedLegalActions = new ArrayList<>();
    private List<HeadlessBattleController.LoadoutSnapshot> pendingLoadouts = new ArrayList<>();
    private final List<PartyLayoutType> pendingPartyLayouts = new ArrayList<>();
    private int pendingDifficulty = 2;
    private boolean inEquipPhase = false;
    private int equipHeroIdx = 0;
    private final List<Item> equipBagSnapshot = new ArrayList<>();
    private final List<int[]> cachedEquipActions = new ArrayList<>();
    private final List<String> cachedEquipDescs = new ArrayList<>();
    private String preBattleSnapshot = "";
    private int preBattleSnapshotLevel = -1;

    // 专家评级先验词典与可调低权重系数（可通过环境变量 SND_EXPERT_PRIOR_WEIGHT 调整）
    private final Map<String, Float> expertHeroPriors = new HashMap<>();
    private final Map<String, Float> expertItemPriors = new HashMap<>();
    private final Map<String, Float> expertModPriors = new HashMap<>();
    private final float expertPriorWeight;

    public HeadlessGymServer() {
        float w = 0.4f;
        try {
            String envW = System.getenv("SND_EXPERT_PRIOR_WEIGHT");
            if (envW != null && !envW.isEmpty()) w = Float.parseFloat(envW);
        } catch (Exception ignored) {}
        this.expertPriorWeight = w;
        loadExpertPriors();
    }

    private void loadExpertPriors() {
        try {
            Path p = Paths.get("data", "expert_priors.json");
            if (!Files.exists(p)) return;
            String raw = Files.readString(p, StandardCharsets.UTF_8);
            JsonValue root = new JsonReader().parse(raw);
            loadPriorSection(root.get("heroes"), expertHeroPriors);
            loadPriorSection(root.get("items"), expertItemPriors);
            loadPriorSection(root.get("modifiers"), expertModPriors);
        } catch (Exception e) {
            System.err.println("[HeadlessGymServer] Failed to load expert_priors.json: " + e.getMessage());
        }
    }

    private static void loadPriorSection(JsonValue section, Map<String, Float> target) {
        if (section == null) return;
        for (JsonValue child = section.child; child != null; child = child.next) {
            if (child.name != null) {
                target.put(child.name, child.asFloat());
            }
        }
    }

    private static String stripTags(String s) {
        return s == null ? "" : s.replaceAll("\\[[^\\]]+\\]", "").trim();
    }

    // 进程入口：隔离游戏内部打印日志到 stderr，只保留干净的 NDJSON 通信通道
    public static void main(String[] args) throws Exception {
        PrintStream ipcOut = System.out;
        System.setOut(System.err);

        HeadlessBattleController.initOnce();
        HeadlessGymServer server = new HeadlessGymServer();

        BufferedReader reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        BufferedWriter writer = new BufferedWriter(new OutputStreamWriter(ipcOut, StandardCharsets.UTF_8));

        String line;
        try {
            while ((line = reader.readLine()) != null) {
            line = line.trim();
            if (line.isEmpty()) continue;
            String resp = server.handleCommand(line);
            writer.write(resp);
            writer.write('\n');
            writer.flush();
            if (line.contains("\"quit\"")) {
                break;
            }
        }
        } catch (Throwable t) {
            if (!(t instanceof OutOfMemoryError)) {
                try { t.printStackTrace(System.err); } catch (Throwable ignored) {}
            }
            Runtime.getRuntime().halt(1);
        } finally {
            try {
                HeadlessBattleController.shutdown();
            } catch (Throwable ignored) {
            }
            Runtime.getRuntime().halt(0);
        }
    }

    private String handleCommand(String jsonLine) {
        String cmd = extractString(jsonLine, "cmd", "");
        switch (cmd) {
            case "hello":
                return buildHelloJson();
            case "reset": {
                long seed = extractLong(jsonLine, "seed", System.nanoTime());
                int diff = extractInt(jsonLine, "difficulty", 2);
                int curriculumStart = extractInt(jsonLine, "curriculum_start_level", 0);
                reset(seed, diff, curriculumStart);
                return buildObsJson();
            }
            case "reset_snapshot": {
                long seed = extractLong(jsonLine, "seed", System.nanoTime());
                String snap = "";
                try {
                    JsonValue jv = new JsonReader().parse(jsonLine);
                    if (jv != null && jv.has("snapshot")) {
                        snap = jv.getString("snapshot", "");
                    }
                } catch (Exception ignored) {
                }
                resetFromSnapshot(snap, seed);
                return buildObsJson();
            }
            case "step":
                return step(jsonLine);
            case "get_loadout_obs":
                return buildLoadoutObsListJson();
            case "select_loadout": {
                int idx = extractInt(jsonLine, "idx", 0);
                if (!pendingLoadouts.isEmpty()) {
                    int safe = Math.max(0, Math.min(idx, pendingLoadouts.size() - 1));
                    ctrl.applyLoadout(pendingLoadouts.get(safe));
                    ctrl.refreshBattleSnapshots();
                    pendingLoadouts.clear();

                }
                return buildObsJson();
            }
            case "loadout_summary":
                return "{\"summary\":" + jsonStr(buildPartyLoadoutSummary()) + "}";
            case "trace_labels":
                return buildTraceLabelsJson();
            case "game_rules":
                return buildGameRulesJson();
            case "quit":
                return "{\"ok\":true}";
            default:
                return "{\"error\":\"unknown cmd\"}";
        }
    }

    public static final String[] BLANK_SUBTYPE_NAMES = {
            "空白（石化）",
            "空白（耗竭）",
            "空白（消耗）",
            "空白（物品）",
            "空白（诅咒）",
            "空白（静滞）",
            "空白（卡住）",
            "空白（失手）",
            "空白（其他）",
    };

    private static final Map<Class<?>, Field> PERSONAL_VAL_FIELD_CACHE = new ConcurrentHashMap<>();
    private static final Field NO_VAL_FIELD;
    static {
        Field nf = null;
        try {
            nf = HeadlessGymServer.class.getDeclaredField("BLANK_SUBTYPE_NAMES");
        } catch (Exception ignored) {
        }
        NO_VAL_FIELD = nf;
    }

    private String buildHelloJson() {
        EffType[] ets = EffType.values();
        StringBuilder eb = new StringBuilder();
        eb.append('[');
        for (int i = 0; i < ets.length; i++) {
            if (i > 0) eb.append(',');
            eb.append(jsonStr(ets[i].name()));
        }
        for (String bn : BLANK_SUBTYPE_NAMES) {
            eb.append(',').append(jsonStr(bn));
        }
        eb.append(']');

        // 导出 191 个 Keyword 的静态原语拆解表：
        // [cond_id, bonus_type_id, bonus_amount, tgt_req_id, allow_type_id, double_act, meta1_id, meta2_id, inflict_id, group_id]
        Keyword[] kws = Keyword.values();
        java.util.Map<String, Integer> condReqIds = new java.util.LinkedHashMap<>();
        java.lang.reflect.Field meta2Field = null;
        try {
            meta2Field = Keyword.class.getDeclaredField("metaKeyword2");
            meta2Field.setAccessible(true);
        } catch (Throwable ignored) {}
        StringBuilder kwb = new StringBuilder();
        kwb.append('[');
        for (int i = 0; i < kws.length; i++) {
            if (i > 0) kwb.append(',');
            Keyword k = kws[i];
            ConditionalBonus cb = k.getConditionalBonus();
            int condId = 0;
            int bonusTypeId = 0;
            int bonusAmt = 0;
            if (cb != null) {
                if (cb.requirement != null) {
                    String cname = cb.requirement.getClass().getName();
                    condId = condReqIds.computeIfAbsent(cname, ignoredKey -> condReqIds.size() + 1);
                }
                if (cb.bonusType != null) {
                    bonusTypeId = cb.bonusType.ordinal() + 1;
                }
                bonusAmt = cb.bonusAmount;
            }
            ConditionalRequirement tr = k.getTargetingConditionalRequirement();
            int tgtReqId = 0;
            if (tr != null) {
                String tname = tr.getClass().getName();
                tgtReqId = condReqIds.computeIfAbsent(tname, ignoredKey -> condReqIds.size() + 1);
            }
            int allowTypeId = k.getAllowType() != null ? k.getAllowType().ordinal() + 1 : 0;
            int doubleAct = k.isDoubleAct() ? 1 : 0;
            int meta1Id = k.getMetaKeyword() != null ? k.getMetaKeyword().ordinal() + 1 : 0;
            int meta2Id = 0;
            if (meta2Field != null) {
                try {
                    Keyword m2 = (Keyword) meta2Field.get(k);
                    if (m2 != null) meta2Id = m2.ordinal() + 1;
                } catch (Throwable ignored) {}
            }
            int inflictId = k.getInflict() != null ? k.getInflict().ordinal() + 1 : 0;
            int groupId = k.getGroupAct() != null ? k.getGroupAct().ordinal() + 1 : 0;
            kwb.append('[').append(condId).append(',').append(bonusTypeId).append(',').append(bonusAmt)
                    .append(',').append(tgtReqId).append(',').append(allowTypeId).append(',').append(doubleAct)
                    .append(',').append(meta1Id).append(',').append(meta2Id).append(',').append(inflictId)
                    .append(',').append(groupId).append(']');
        }
        kwb.append(']');

        return "{\"ok\":true"
                + ",\"num_eff_types\":" + (ets.length + BLANK_SUBTYPE_NAMES.length)
                + ",\"num_keywords\":" + kws.length
                + ",\"num_hero_cols\":" + HeroCol.values().length
                + ",\"num_ent_sizes\":" + EntSize.values().length
                + ",\"num_cond_reqs\":" + condReqIds.size()
                + ",\"num_bonus_types\":" + ConditionalBonusType.values().length
                + ",\"num_allow_types\":" + KeywordAllowType.values().length
                + ",\"kw_specs\":" + kwb
                + ",\"eff_names\":" + eb
                + "}";
    }

    private void reset(long seed, int difficultyIdx) {
        reset(seed, difficultyIdx, 0);
    }

    private void reset(long seed, int difficultyIdx, int curriculumStartLevel) {
        ctrl = new HeadlessBattleController(seed);
        curriculumStartLevel = Math.max(0, curriculumStartLevel);
        this.curriculumStartLevel = curriculumStartLevel;
        this.curriculumTargetLevel = curriculumStartLevel > 0 ? curriculumStartLevel + 1 : 0;
        pendingDifficulty = difficultyIdx;
        pendingLoadouts.clear();
        pendingPartyLayouts.clear();
        // 开局提供 3 个已解锁的队伍模板供 AI 选择：基础 + 2 个随机解锁队伍
        java.util.Random layoutRng = new java.util.Random(seed ^ 0x5DEECE66DL);
        pendingPartyLayouts.add(PartyLayoutType.基础);
        PartyLayoutType[] allLayouts = PartyLayoutType.exceptBasic();
        for (int tries = 0; tries < 32 && pendingPartyLayouts.size() < 3 && allLayouts.length > 0; tries++) {
            PartyLayoutType cand = allLayouts[layoutRng.nextInt(allLayouts.length)];
            if (!pendingPartyLayouts.contains(cand)) {
                pendingPartyLayouts.add(cand);
            }
        }
        currentBattleLevel = 0;
        preBattleSnapshot = "";
        preBattleSnapshotLevel = -1;
        inEquipPhase = false;
        equipHeroIdx = 0;
        equipBagSnapshot.clear();
        cachedEquipActions.clear();
        cachedEquipDescs.clear();
        if (curriculumStartLevel > 0) {
            pendingPartyLayouts.clear();
            PartyLayoutType[] layouts = PartyLayoutType.exceptBasic();
            PartyLayoutType layout = layouts.length == 0 ? PartyLayoutType.基础 : layouts[(int) Math.floorMod(seed, layouts.length)];
            ctrl.startCurriculumRun(difficultyIdx, layout, curriculumStartLevel, seed);
            currentBattleLevel = curriculumStartLevel;
            initBattleTracking();
            return;
        }
    }

    private void resetFromSnapshot(String snapStr, long seed) {
        SaveState ss = null;
        if (snapStr != null && !snapStr.isEmpty()) {
            try {
                ss = SaveState.loadRawString(snapStr);
            } catch (Exception ignored) {
                ss = null;
            }
            if (ss == null || ss.dungeonContext == null) {
                try {
                    ss = SaveState.loadPasteModeString(snapStr, false);
                } catch (Exception ignored) {
                    ss = null;
                }
            }
        }
        if (ss == null || ss.dungeonContext == null) {
            reset(seed, pendingDifficulty);
            return;
        }
        ctrl = new HeadlessBattleController(seed);
        ctrl.loadFromContext(ss.dungeonContext);
        pendingLoadouts.clear();
        pendingPartyLayouts.clear();
        currentBattleLevel = 0;
        preBattleSnapshot = snapStr;
        preBattleSnapshotLevel = ss.dungeonContext.getCurrentLevelNumber();
        inEquipPhase = false;
        equipHeroIdx = 0;
        equipBagSnapshot.clear();
        cachedEquipActions.clear();
        cachedEquipDescs.clear();
        beginEquipPhaseIfNeeded();
    }

    private void capturePreBattleSnapshot() {
        if (ctrl == null || ctrl.getContext() == null) return;
        int lvl = ctrl.getContext().getCurrentLevelNumber();
        if (lvl == preBattleSnapshotLevel && !preBattleSnapshot.isEmpty()) return;
        try {
            SaveState ss = new SaveState(ctrl.getContext(), new ArrayList<>(), "", new ArrayList<>());
            preBattleSnapshot = ss.getSaveString();
            preBattleSnapshotLevel = lvl;
        } catch (Exception ignored) {
        }
    }

    // 初始化单场战斗的奖励追踪基线（敌方总分上限与血量势能起点）
    private void initBattleTracking() {
        rollingStoppedThisTurn = false;
        actionsThisTurn = 0;
        denseRewardThisBattle = 0f;
        rewardedDeadEnemies.clear();
        penalizedDeadHeroes.clear();
        prevHeroHp.clear();
        prevHeroIncoming.clear();
        prevMonsterHp.clear();
        remainingKillCap = 0f;

        if (ctrl == null || ctrl.isRunEnded()) return;
        Snapshot present = ctrl.getPresent();
        Snapshot future = ctrl.getFuture();
        if (present == null) return;

        currentBattleLevel = ctrl.getContext().getCurrentLevelNumber();
        capturePreBattleSnapshot();
        for (EntState ms : present.getStates(false, null)) {
            if (!ms.isDead() && !ms.isFled()) {
                remainingKillCap += killValue(ms.getEnt().getSize());
                prevMonsterHp.put(ms.getEnt(), ms.getHp());
            }
        }
        for (EntState hs : present.getStates(true, null)) {
            prevHeroHp.put(hs.getEnt(), hs.getHp());
            prevHeroIncoming.put(hs.getEnt(), hs.getIncomingDamage());
        }
        prevPhi = computeHpPhi(present);
        prevSaveCheckTurn = present.getTurn();
        prevFutureDeadCount = countLivingFutureDead(present, future);
    }

    private int countLivingFutureDead(Snapshot present, Snapshot future) {
        if (present == null || future == null) return 0;
        int cnt = 0;
        for (EntState hs : present.getStates(true, null)) {
            if (hs.isDead()) continue;
            EntState fhs = future.getState(hs.getEnt());
            if (fhs != null && fhs.isDead()) cnt++;
        }
        return cnt;
    }

    // 执行一步决策并结算奖励、回合推进与战后阶段流转
    private String step(String jsonLine) {
        if (ctrl == null || ctrl.isRunEnded()) {
            return "{\"obs\":" + buildObsJson() + ",\"reward\":0.0,\"done\":true,\"info\":{\"victory\":" + (ctrl != null && ctrl.isRunVictory()) + "}}";
        }

        float reward = -0.0002f; // r_step
        String phase = getCurrentPhaseName();

        if ("PARTY_SELECT".equals(phase)) {
            int actIdx = extractInt(jsonLine, "act_idx", 0);
            int safeIdx = Math.max(0, Math.min(actIdx, pendingPartyLayouts.size() - 1));
            PartyLayoutType chosen = pendingPartyLayouts.get(safeIdx);
            pendingPartyLayouts.clear();
            ctrl.startClassicRun(pendingDifficulty, chosen);
            currentBattleLevel = -1;
            initBattleTracking();
            return "{\"obs\":" + buildObsJson() + ",\"reward\":" + reward + ",\"done\":false,\"info\":{}}";
        }

        if ("ROLLING".equals(phase)) {
            int stop = extractInt(jsonLine, "stop", 0);
            if (stop == 1) {
                rollingStoppedThisTurn = true;
            } else {
                boolean[] lock = extractBoolArray(jsonLine, "lock", 16);
                ctrl.rerollHeroes(lock);
                if (ctrl.getRerollsRemaining() <= 0) {
                    rollingStoppedThisTurn = true;
                }
            }
            return "{\"obs\":" + buildObsJson() + ",\"reward\":" + reward + ",\"done\":false,\"info\":{}}";
        }

        if ("EQUIP_PHASE".equals(phase)) {
            int actIdx = extractInt(jsonLine, "act_idx", 0);
            if (cachedEquipActions.isEmpty()) {
                rebuildEquipActions();
            }
            if (!cachedEquipActions.isEmpty()) {
                int safeIdx = Math.max(0, Math.min(actIdx, cachedEquipActions.size() - 1));
                int[] ea = cachedEquipActions.get(safeIdx);
                List<Hero> heroes = ctrl.getContext().getParty().getHeroes();
                if (ea[0] == 5 && ea[1] >= 0 && ea[1] < equipBagSnapshot.size() && ea[2] >= 0 && ea[2] < heroes.size()) {
                    Item it = equipBagSnapshot.get(ea[1]);
                    Hero h = heroes.get(ea[2]);
                    if (it.canEquip(h) && h.getItems().size() < h.getNumberItemSlots()) {
                        h.addItem(it, h.getItems().size());
                        h.getBlankState();
                        ctrl.getContext().getParty().removeItem(it);
                    }
                    advanceEquipHeroIfDone();
                } else {
                    equipHeroIdx++;
                    advanceEquipHeroIfDone();
                }
            } else {
                equipHeroIdx++;
                advanceEquipHeroIfDone();
            }
            return "{\"obs\":" + buildObsJson() + ",\"reward\":0.0,\"done\":false,\"info\":{\"equip_done\":" + (!inEquipPhase) + "}}";
        }

        if ("LEVEL_END_HERO".equals(phase) || "LEVEL_END_ITEM".equals(phase)) {
            int actIdx = extractInt(jsonLine, "act_idx", 0);
            ctrl.chooseOptionRaw(actIdx);
            if (!ctrl.hasPendingChoices() && !ctrl.isRunEnded()) {
                // 所有战后事件领取完毕后，生成候选配装方案（方案0为静态优化，其余尝试包里被忽略的词条物品）
                pendingLoadouts.clear();
                beginEquipPhaseIfNeeded();

            }
            return "{\"obs\":" + buildObsJson() + ",\"reward\":" + reward + ",\"done\":" + ctrl.isRunEnded() + ",\"info\":{\"num_loadouts\":" + pendingLoadouts.size() + "}}";
        }

        // TARGETING phase
        int actIdx = extractInt(jsonLine, "act_idx", -1);
        if (cachedLegalActions.isEmpty()) {
            cachedLegalActions = ctrl.getLegalActions();
        }
        if (actIdx < 0 || actIdx >= cachedLegalActions.size()) {
            actIdx = cachedLegalActions.size() - 1; // fallback END_TURN
        }
        HeadlessBattleController.LegalAction action = cachedLegalActions.get(actIdx);
        actionsThisTurn++;
        if (actionsThisTurn >= MAX_ACTIONS_PER_TURN && action.kind != HeadlessBattleController.LegalAction.Kind.END_TURN) {
            action = cachedLegalActions.get(cachedLegalActions.size() - 1);
        }

        int prevTurn = ctrl.getPresent().getTurn();
        boolean turnEnded = (action.kind == HeadlessBattleController.LegalAction.Kind.END_TURN);
        ctrl.stepAction(action);

        // Compute dense + event + hp potential rewards from state diff
        Snapshot present = ctrl.getPresent();
        Snapshot future = ctrl.getFuture();

        reward += computeStepBattleReward(present, future);

        if (turnEnded && !ctrl.isBattleOver()) {
            rollingStoppedThisTurn = false;
            actionsThisTurn = 0;
            if (present.getTurn() >= MAX_TURNS_PER_BATTLE) {
                // Force battle loss on infinite turn cap
                reward += -0.5f;
                return "{\"obs\":" + buildObsJson() + ",\"reward\":" + reward + ",\"done\":true,\"info\":{\"victory\":false,\"turn_cap\":true}}";
            }
        }

        boolean done = false;
        boolean runVictory = false;
        boolean battleJustEnded = ctrl.isBattleOver();
        int nonPermaDeaths = 0;
        int nonPermaTotal = 0;

        if (battleJustEnded) {
            for (EntState hs : present.getStates(true, null)) {
                boolean isPerma = false;
                for (Personal p : hs.getActivePersonals()) {
                    if (p.stopResurrect()) {
                        isPerma = true;
                        break;
                    }
                }
                if (!isPerma) {
                    nonPermaTotal++;
                    if (hs.isDead()) nonPermaDeaths++;
                }
            }
            if (ctrl.isVictory()) {
                int clearedLvl = Math.max(1, ctrl.getContext().getCurrentLevelNumber());
                reward += ctrl.getContext().isBossFight()
                        ? (0.30f + 0.018f * clearedLvl)
                        : (0.08f + 0.010f * clearedLvl);
                if (curriculumTargetLevel > 0 && clearedLvl == curriculumTargetLevel) {
                    done = true;
                    runVictory = true;
                    reward += 5.0f;
                } else {
                    ctrl.advanceAfterBattle();
                }
                if (done) {
                    // The requested curriculum pair is complete; do not advance into another level.
                } else if (ctrl.isRunEnded()) {
                    done = true;
                    runVictory = ctrl.isRunVictory();
                    reward += runVictory ? 5.0f : -0.5f;
                } else if (!ctrl.hasPendingChoices()) {
                    beginEquipPhaseIfNeeded();


                }
            } else {
                if (curriculumTargetLevel == 0 || ctrl.getContext().getCurrentLevelNumber() < curriculumTargetLevel) {
                    ctrl.advanceAfterBattle();
                }
                done = true;
                runVictory = false;
                reward += -0.5f;
            }
        }

        float nonPermaDeathRate = nonPermaTotal > 0 ? (float) nonPermaDeaths / nonPermaTotal : 0f;
        String info = "{\"victory\":" + runVictory
                + ",\"battle_ended\":" + battleJustEnded
                + ",\"non_perma_death_rate\":" + nonPermaDeathRate
                + ",\"level\":" + ctrl.getContext().getCurrentLevelNumber()
                + ((done && !runVictory && !preBattleSnapshot.isEmpty())
                        ? (",\"pre_battle_snapshot\":" + jsonStr(preBattleSnapshot))
                        : "")
                + "}";

        return "{\"obs\":" + buildObsJson()
                + ",\"reward\":" + reward
                + ",\"done\":" + done
                + ",\"info\":" + info + "}";
    }

    // 计算战斗内单步奖励：封顶稠密操作分 + 防刷分击杀池 + 区分永死的阵亡惩罚 + 血量势能差
    private float computeStepBattleReward(Snapshot present, Snapshot future) {
        if (present == null) return 0f;
        float r = 0f;

        // 1. Dense damage, block, heal (capped per battle)
        float effDmg = 0f;
        float effHeal = 0f;
        float effBlock = 0f;

        for (EntState ms : present.getStates(false, null)) {
            Ent m = ms.getEnt();
            int prev = prevMonsterHp.getOrDefault(m, ms.getHp());
            int curr = Math.max(0, ms.getHp());
            if (curr < prev) {
                effDmg += (prev - curr);
            }
            prevMonsterHp.put(m, curr);

            // Kill / Flee event reward (capped by initial enemy pool)
            if ((ms.isDead() || ms.isFled()) && !rewardedDeadEnemies.contains(m)) {
                rewardedDeadEnemies.add(m);
                float kv = Math.min(remainingKillCap, killValue(m.getSize()));
                remainingKillCap -= kv;
                r += kv;
            }
        }

        for (EntState hs : present.getStates(true, null)) {
            Ent h = hs.getEnt();
            int prevHp = prevHeroHp.getOrDefault(h, hs.getHp());
            int currHp = Math.max(0, hs.getHp());
            if (currHp > prevHp) {
                effHeal += (currHp - prevHp);
            }
            prevHeroHp.put(h, currHp);

            int prevInc = prevHeroIncoming.getOrDefault(h, 0);
            int currInc = hs.getIncomingDamage();
            if (currInc < prevInc && !hs.isDead()) {
                effBlock += (prevInc - currInc);
            }
            prevHeroIncoming.put(h, currInc);

            // Hero death penalty (permadeath vs normal half-HP revive)
            if (hs.isDead() && !penalizedDeadHeroes.contains(h)) {
                penalizedDeadHeroes.add(h);
                boolean isPerma = false;
                for (Personal p : hs.getActivePersonals()) {
                    if (p.stopResurrect()) {
                        isPerma = true;
                        break;
                    }
                }
                r += isPerma ? -0.18f : -0.06f;
            }
        }

        float effSave = 0f;
        if (!ctrl.isBattleOver() && future != null) {
            int currFutureDead = countLivingFutureDead(present, future);
            int curTurn = present.getTurn();
            if (curTurn != prevSaveCheckTurn) {
                prevSaveCheckTurn = curTurn;
            } else if (currFutureDead < prevFutureDeadCount) {
                effSave = prevFutureDeadCount - currFutureDead;
            }
            prevFutureDeadCount = currFutureDead;
        }

        float denseAdd = 0.001f * effDmg + 0.003f * (effBlock + effHeal) + 0.015f * effSave;
        float allowedDense = Math.max(0f, DENSE_BATTLE_CAP - denseRewardThisBattle);
        float actualDense = Math.min(allowedDense, denseAdd);
        denseRewardThisBattle += actualDense;
        r += actualDense;

        // 2. Within-battle HP potential shaping
        float currPhi = computeHpPhi(present);
        r += (currPhi - prevPhi);
        prevPhi = currPhi;

        return r;
    }

    private float computeHpPhi(Snapshot present) {
        List<EntState> heroes = present.getStates(true, null);
        if (heroes.isEmpty()) return 0f;
        float sum = 0f;
        for (EntState hs : heroes) {
            float maxHp = Math.max(1, hs.getMaxHp());
            sum += Math.max(0f, hs.getHp()) / maxHp;
        }
        return HP_PHI_COEF * (sum / heroes.size());
    }

    private float killValue(EntSize size) {
        if (size == null) return 0.015f;
        switch (size) {
            case small: return 0.005f;
            case reg: return 0.015f;
            case big: return 0.03f;
            case huge: return 0.06f;
            default: return 0.015f;
        }
    }

    private void beginEquipPhaseIfNeeded() {
        if (ctrl == null || ctrl.isRunEnded() || ctrl.getContext() == null || ctrl.getContext().getParty() == null) {
            inEquipPhase = false;
            return;
        }
        DungeonContext ctx = ctrl.getContext();
        List<Hero> heroes = ctx.getParty().getHeroes();
        for (Hero h : heroes) {
            for (Item it : new ArrayList<>(h.getItems())) {
                h.removeItem(it);
                if (!h.getItems().contains(it)) {
                    ctx.getParty().addItem(it);
                }
            }
            h.getBlankState();
        }
        List<Item> bag = ctx.getParty().getItems(false);
        capturePreBattleSnapshot();
        if (bag.isEmpty()) {
            inEquipPhase = false;
            equipHeroIdx = 0;
            equipBagSnapshot.clear();
            cachedEquipActions.clear();
            cachedEquipDescs.clear();
            ctrl.finishPendingChoicesIfEmpty();
            initBattleTracking();
            return;
        }
        inEquipPhase = true;
        equipHeroIdx = 0;
        advanceEquipHeroIfDone();
    }

    private void advanceEquipHeroIfDone() {
        if (ctrl == null || ctrl.getContext() == null || ctrl.getContext().getParty() == null) {
            inEquipPhase = false;
            return;
        }
        DungeonContext ctx = ctrl.getContext();
        List<Hero> heroes = ctx.getParty().getHeroes();
        while (inEquipPhase) {
            List<Item> bag = ctx.getParty().getItems(false);
            if (bag.isEmpty() || equipHeroIdx >= heroes.size()) {
                inEquipPhase = false;
                equipHeroIdx = 0;
                equipBagSnapshot.clear();
                cachedEquipActions.clear();
                cachedEquipDescs.clear();
                ctrl.finishPendingChoicesIfEmpty();
                initBattleTracking();
                return;
            }
            Hero curHero = heroes.get(equipHeroIdx);
            int openSlots = Math.max(0, curHero.getNumberItemSlots() - curHero.getItems().size());
            boolean anyCanEquip = false;
            if (openSlots > 0) {
                for (Item it : bag) {
                    if (it.canEquip(curHero)) {
                        anyCanEquip = true;
                        break;
                    }
                }
            }
            if (!anyCanEquip) {
                equipHeroIdx++;
                continue;
            }
            rebuildEquipActions();
            return;
        }
    }

    private void rebuildEquipActions() {
        equipBagSnapshot.clear();
        cachedEquipActions.clear();
        cachedEquipDescs.clear();
        if (!inEquipPhase || ctrl == null || ctrl.getContext() == null || ctrl.getContext().getParty() == null) {
            return;
        }
        DungeonContext ctx = ctrl.getContext();
        List<Hero> heroes = ctx.getParty().getHeroes();
        if (equipHeroIdx < 0 || equipHeroIdx >= heroes.size()) {
            return;
        }
        Hero curHero = heroes.get(equipHeroIdx);
        String curHeroName = stripTags(curHero.getName(true));
        int curOpenSlots = Math.max(0, curHero.getNumberItemSlots() - curHero.getItems().size());
        equipBagSnapshot.addAll(ctx.getParty().getItems(false));

        int laterOpenSlots = 0;
        for (int k = equipHeroIdx + 1; k < heroes.size(); k++) {
            Hero hk = heroes.get(k);
            laterOpenSlots += Math.max(0, hk.getNumberItemSlots() - hk.getItems().size());
        }
        int totalForced = 0;
        List<Integer> orphanForced = new ArrayList<>();
        for (int i = 0; i < equipBagSnapshot.size(); i++) {
            Item it = equipBagSnapshot.get(i);
            if (!it.isForceEquip()) continue;
            totalForced++;
            if (it.canEquip(curHero)) {
                boolean anyLaterCanEquip = false;
                for (int k = equipHeroIdx + 1; k < heroes.size(); k++) {
                    Hero hk = heroes.get(k);
                    if (it.canEquip(hk) && hk.getItems().size() < hk.getNumberItemSlots()) {
                        anyLaterCanEquip = true;
                        break;
                    }
                }
                if (!anyLaterCanEquip) {
                    orphanForced.add(i);
                }
            }
        }
        boolean mustEquipForced = !orphanForced.isEmpty() || (totalForced > laterOpenSlots);
        boolean onlyOrphan = !orphanForced.isEmpty() && curOpenSlots <= orphanForced.size();
        boolean onlyForced = mustEquipForced && (totalForced >= laterOpenSlots + curOpenSlots);

        if (curOpenSlots > 0) {
            for (int i = 0; i < equipBagSnapshot.size(); i++) {
                Item it = equipBagSnapshot.get(i);
                if (!it.canEquip(curHero)) continue;
                if (onlyOrphan && !orphanForced.contains(i)) continue;
                if (!onlyOrphan && onlyForced && !it.isForceEquip()) continue;
                cachedEquipActions.add(new int[]{5, i, equipHeroIdx});
                String fTag = it.isForceEquip() ? "[强制]" : "";
                cachedEquipDescs.add("装上" + fTag + ": " + stripTags(it.getName()) + " -> " + curHeroName);
            }
        }
        if (!mustEquipForced || cachedEquipActions.isEmpty()) {
            cachedEquipActions.add(new int[]{6, -1, equipHeroIdx});
            String nextDesc = (equipHeroIdx + 1 < heroes.size())
                    ? ("完成 " + curHeroName + " 配装 -> 下一位")
                    : ("完成 " + curHeroName + " 配装 -> 开战");
            cachedEquipDescs.add(nextDesc);
        }
    }

    // 从实际游戏资源导出课程所需规则快照：关卡序列、Boss、地区敌人、英雄/物品/效果词表
    private String buildGameRulesJson() {
        int diff = Math.max(0, Math.min(pendingDifficulty, Difficulty.values().length - 1));
        ContextConfig cfg = Mode.CLASSIC.getConfigs().get(diff);
        StringBuilder sb = new StringBuilder(1 << 18);
        sb.append("{\"difficulty\":").append(diff);
        sb.append(",\"difficulty_name\":").append(jsonStr(Difficulty.values()[diff].name()));
        sb.append(",\"total_length\":").append(cfg.getTotalLength());

        int[] bossLevels = cfg.getBossLevels();
        sb.append(",\"boss_levels\":[");
        for (int i = 0; i < bossLevels.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(bossLevels[i]);
        }
        sb.append(']');

        List<Zone> zoneSeq = new ArrayList<>();
        for (TP<Zone, Integer> tp : cfg.getDefaultLevelTypes()) {
            for (int i = 0; i < tp.b; i++) zoneSeq.add(tp.a);
        }
        sb.append(",\"level_types\":[");
        List<TP<Zone, Integer>> types = cfg.getDefaultLevelTypes();
        for (int i = 0; i < types.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append("{\"zone\":").append(jsonStr(types.get(i).a.name()))
              .append(",\"count\":").append(types.get(i).b).append('}');
        }
        sb.append(']');

        int total = cfg.getTotalLength();
        sb.append(",\"levels\":[");
        for (int lv = 1; lv <= total; lv++) {
            if (lv > 1) sb.append(',');
            Zone zone = lv - 1 < zoneSeq.size()
                    ? zoneSeq.get(lv - 1)
                    : (zoneSeq.isEmpty() ? Zone.All : zoneSeq.get(zoneSeq.size() - 1));
            boolean boss = cfg.isBoss(lv);
            sb.append("{\"level\":").append(lv)
              .append(",\"zone\":").append(jsonStr(zone.name()))
              .append(",\"boss\":").append(boss)
              .append('}');
        }
        sb.append(']');

        sb.append(",\"zones\":[");
        Zone[] zones = Zone.values();
        for (int zi = 0; zi < zones.length; zi++) {
            if (zi > 0) sb.append(',');
            Zone z = zones[zi];
            sb.append("{\"zone\":").append(jsonStr(z.name()))
              .append(",\"monsters\":[");
            List<MonsterType> mons = z.validMonsters;
            for (int mi = 0; mi < mons.size(); mi++) {
                if (mi > 0) sb.append(',');
                appendMonsterRuleJson(sb, mons.get(mi));
            }
            sb.append("],\"boss_monsters\":[");
            List<MonsterType> bosses = BossTemplateLibrary.getAllBossMonsters(z);
            for (int mi = 0; mi < bosses.size(); mi++) {
                if (mi > 0) sb.append(',');
                appendMonsterRuleJson(sb, bosses.get(mi));
            }
            sb.append("]}");
        }
        sb.append(']');

        sb.append(",\"heroes\":[");
        List<HeroType> heroes = HeroTypeLib.getMasterCopy();
        for (int hi = 0; hi < heroes.size(); hi++) {
            if (hi > 0) sb.append(',');
            HeroType ht = heroes.get(hi);
            sb.append("{\"name\":").append(jsonStr(ht.getName()))
              .append(",\"hp\":").append(ht.hp)
              .append(",\"size\":").append(jsonStr(ht.size.name()))
              .append(",\"sides\":");
            appendSideListJson(sb, ht.sides);
            sb.append('}');
        }
        sb.append(']');

        sb.append(",\"items\":[");
        List<Item> items = ItemLib.getMasterCopy();
        for (int ii = 0; ii < items.size(); ii++) {
            if (ii > 0) sb.append(',');
            Item it = items.get(ii);
            int tier = it.hasTier() ? it.getTier() : 0;
            sb.append("{\"name\":").append(jsonStr(it.getName()))
              .append(",\"tier\":").append(tier).append('}');
        }
        sb.append(']');

        sb.append(",\"eff_types\":[");
        EffType[] ets = EffType.values();
        for (int i = 0; i < ets.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(ets[i].name()));
        }
        sb.append(']');
        sb.append(",\"blank_subtypes\":[");
        for (int i = 0; i < BLANK_SUBTYPE_NAMES.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(BLANK_SUBTYPE_NAMES[i]));
        }
        sb.append(']');
        sb.append(",\"keywords\":[");
        Keyword[] kws = Keyword.values();
        for (int i = 0; i < kws.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(kws[i].name()));
        }
        sb.append(']');
        sb.append('}');
        return sb.toString();
    }

    private void appendMonsterRuleJson(StringBuilder sb, MonsterType mt) {
        sb.append("{\"name\":").append(jsonStr(mt.getName()))
          .append(",\"hp\":").append(mt.hp)
          .append(",\"size\":").append(jsonStr(mt.size.name()))
          .append(",\"min_in_fight\":").append(mt.getMinInFight())
          .append(",\"max_in_fight\":").append(mt.getMaxInFight())
          .append(",\"sides\":");
        appendSideListJson(sb, mt.sides);
        sb.append('}');
    }

    private void appendSideListJson(StringBuilder sb, EntSide[] sides) {
        sb.append('[');
        if (sides != null) {
            for (int i = 0; i < sides.length; i++) {
                if (i > 0) sb.append(',');
                Eff eff = sides[i] != null ? sides[i].getBaseEffect() : null;
                if (eff == null) {
                    sb.append("{\"t\":null,\"v\":0,\"kw\":[]}");
                    continue;
                }
                sb.append("{\"t\":").append(jsonStr(eff.getType().name()))
                  .append(",\"v\":").append(eff.getValue())
                  .append(",\"kw\":[");
                List<Keyword> kws = eff.getKeywords();
                if (kws != null) {
                    for (int k = 0; k < kws.size(); k++) {
                        if (k > 0) sb.append(',');
                        sb.append(jsonStr(kws.get(k).name()));
                    }
                }
                sb.append("]}");
            }
        }
        sb.append(']');
    }

    private String getCurrentPhaseName() {
        if (!pendingPartyLayouts.isEmpty()) {
            return "PARTY_SELECT";
        }
        if (ctrl.hasPendingChoices()) {
            List<Choosable> opts = ctrl.getPendingChoiceOptions();
            if (!opts.isEmpty() && opts.get(0) instanceof Item) {
                return "LEVEL_END_ITEM";
            }
            return "LEVEL_END_HERO";
        }
        if (inEquipPhase) {
            return "EQUIP_PHASE";
        }
        if (!ctrl.isBattleOver() && !rollingStoppedThisTurn && ctrl.getRerollsRemaining() > 0) {
            return "ROLLING";
        }
        return "TARGETING";
    }

    // 方案2（Value Reranking）：为每个候选配装生成开局观测，供 Python 价值头批量打分
    private String buildLoadoutObsListJson() {
        if (pendingLoadouts.isEmpty()) {
            return "{\"obs_list\":[]}";
        }
        StringBuilder sb = new StringBuilder(8192);
        sb.append("{\"obs_list\":[");
        for (int i = 0; i < pendingLoadouts.size(); i++) {
            if (i > 0) sb.append(',');
            ctrl.applyLoadout(pendingLoadouts.get(i));
            ctrl.refreshBattleSnapshots();
            sb.append(buildObsJson());
        }
        // Restore candidate 0 until Python explicitly selects the winner
        ctrl.applyLoadout(pendingLoadouts.get(0));
        ctrl.refreshBattleSnapshots();
        sb.append("]}");
        return sb.toString();
    }

    // 将当前完整场面（全局、英雄、怪物、法术、选项、合法动作）序列化为 JSON 观测
    private String buildObsJson() {
        String phase = getCurrentPhaseName();
        DungeonContext ctx = ctrl.getContext();
        Snapshot present = ctrl.getPresent();
        Snapshot future = ctrl.getFuture();

        StringBuilder sb = new StringBuilder(4096);
        sb.append("{\"phase\":\"").append(phase).append('"');
        sb.append(",\"level\":").append(ctx != null ? ctx.getCurrentLevelNumber() : 0);
        sb.append(",\"total_levels\":").append(ctx != null ? ctx.getTotalLength() : 20);
        sb.append(",\"is_boss\":").append(ctx != null && ctx.isBossFight() ? 1 : 0);
        sb.append(",\"turn\":").append(present != null ? present.getTurn() : 0);
        sb.append(",\"rerolls\":").append(ctx != null ? ctrl.getRerollsRemaining() : 0);
        sb.append(",\"cantrips\":[");
        List<String> cantrips = ctrl.getLastCantripEvents();
        for (int i = 0; i < cantrips.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(cantrips.get(i)));
        }
        sb.append(']');
        sb.append(",\"mana\":").append(present != null ? present.getTotalMana() : 0);
        sb.append(",\"max_mana\":").append(present != null ? present.getMaxMana() : 0);

        // Modifiers (empty in Stage 1 Normal mode)
        sb.append(",\"modifiers\":[");
        if (ctx != null) {
            List<Modifier> mods = ctrl.getActiveModifiers();
            for (int i = 0; i < mods.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append(Math.floorMod(mods.get(i).getName().hashCode(), 512));
            }
        }
        sb.append(']');

        // Global end-turn death summary
        appendGlobalEndTurnSummary(sb, present, future);

        // Heroes
        List<Ent> heroEnts = new ArrayList<>();
        sb.append(",\"heroes\":[");
        if ("EQUIP_PHASE".equals(phase) && ctx != null && ctx.getParty() != null) {
            List<Hero> pHeroes = ctx.getParty().getHeroes();
            for (int i = 0; i < pHeroes.size(); i++) {
                if (i > 0) sb.append(',');
                Hero h = pHeroes.get(i);
                heroEnts.add(h);
                EntState hs = new EntState(h, null, ctx.getModifierGlobalsIncludingLinked());
                int openSlots = Math.max(0, h.getNumberItemSlots() - h.getItems().size());
                appendHeroJson(sb, h, hs, hs, false, i == equipHeroIdx, openSlots);
            }
        } else
        if (present != null) {
            List<EntState> hStates = present.getStates(true, null);
            for (int i = 0; i < hStates.size(); i++) {
                if (i > 0) sb.append(',');
                EntState hs = hStates.get(i);
                Hero h = (Hero) hs.getEnt();
                heroEnts.add(h);
                EntState fhs = future != null ? future.getState(h) : null;
                appendHeroJson(sb, h, hs, fhs, ctrl.isHeroUsedThisTurn(h), false, 0);
            }
        }
        sb.append(']');

        // Monsters
        List<Ent> monsterEnts = new ArrayList<>();
        sb.append(",\"monsters\":[");
        if ("EQUIP_PHASE".equals(phase) && ctx != null && ctx.getCurrentLevel() != null) {
            List<MonsterType> nextMons = ctx.getCurrentLevel().getMonsterList();
            for (int i = 0; i < nextMons.size(); i++) {
                if (i > 0) sb.append(',');
                Monster m = nextMons.get(i).makeEnt();
                EntState ms = new EntState(m, null, ctx.getModifierGlobalsIncludingLinked());
                monsterEnts.add(m);
                appendPreviewMonsterJson(sb, ms);
            }
        } else
        if (present != null) {
            List<EntState> mStates = present.getStates(false, null);
            for (int i = 0; i < mStates.size(); i++) {
                if (i > 0) sb.append(',');
                EntState ms = mStates.get(i);
                monsterEnts.add(ms.getEnt());
                appendMonsterJson(sb, ms, present, future, heroEnts);
            }
            List<Monster> reinf = present.getReinforcements();
            if (reinf != null) {
                for (int i = 0; i < reinf.size(); i++) {
                    if (!mStates.isEmpty() || i > 0) sb.append(',');
                    Monster rm = reinf.get(i);
                    EntState rms = new EntState(rm, null, ctx != null ? ctx.getModifierGlobalsIncludingLinked() : new ArrayList<>());
                    appendPreviewMonsterJson(sb, rms, true);
                }
            }
        }
        sb.append(']');

        // Abilities (Spells + Tactics: exported in BOTH ROLLING and TARGETING so rolling knows Tactic targets)
        List<Ability> abilityList = new ArrayList<>();
        sb.append(",\"abilities\":[");
        if (present != null && ("ROLLING".equals(phase) || "TARGETING".equals(phase))) {
            List<TP<Ability, Boolean>> abilities = SpellUtils.getAvailableSpells(present);
            int aIdx = 0;
            for (TP<Ability, Boolean> tp : abilities) {
                Ability ab = tp.a;
                if (!present.isAbilityAvailable(ab)) continue;
                boolean isTactic = ab instanceof Tactic;
                boolean canCast = ab.isUsable(present);
                int tacticCost = isTactic ? ((Tactic) ab).getNumCost() : 0;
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
                if (isTactic) {
                    Tactic tac = (Tactic) ab;
                    if (canCast) {
                        List<Integer> usedIdx = tac.getUsedHeroIndices(present);
                        if (usedIdx != null) {
                            for (int ci = 0; ci < usedIdx.size(); ci++) {
                                if (ci > 0) sb.append(',');
                                sb.append(usedIdx.get(ci));
                            }
                        }
                    } else if (tac.debugGetTacticCost() != null) {
                        List<EntState> wantHeroes = tac.debugGetTacticCost().getHeroesWhoWantToBeUsedForTactic(present);
                        if (wantHeroes != null) {
                            int ci = 0;
                            for (EntState wh : wantHeroes) {
                                int hi = heroEnts.indexOf(wh.getEnt());
                                if (hi >= 0) {
                                    if (ci > 0) sb.append(',');
                                    sb.append(hi);
                                    ci++;
                                }
                            }
                        }
                    }
                }
                sb.append(']');
                sb.append(",\"tactic_costs\":");
                appendTacticCostVecJson(sb, ab);
                sb.append(",\"eff\":");
                appendEffJson(sb, eff);
                appendAbilityEffExtras(sb, eff);
                sb.append('}');
            }
        }
        sb.append(']');

        // Options (party select, post-battle rewards, upgrades, modifiers & rare events)
        sb.append(",\"options\":[");
        if ("EQUIP_PHASE".equals(phase)) {
            rebuildEquipActions();
            for (int i = 0; i < equipBagSnapshot.size(); i++) {
                if (i > 0) sb.append(',');
                Item it = equipBagSnapshot.get(i);
                sb.append("{\"type\":5")
                        .append(",\"tier\":").append(it.getTier())
                        .append(",\"col\":-1")
                        .append(",\"hero_idx\":").append(equipHeroIdx)
                        .append(",\"slot_idx\":").append(it.isForceEquip() ? 1 : 0)
                        .append(",\"prior\":0.0");
                appendOptionDetailJson(sb, it);
                sb.append('}');
            }
        } else
        if ("PARTY_SELECT".equals(phase)) {
            for (int i = 0; i < pendingPartyLayouts.size(); i++) {
                if (i > 0) sb.append(',');
                PartyLayoutType pl = pendingPartyLayouts.get(i);
                HeroCol[] cols = pl.getColsInstance();
                int primaryCol = (cols != null && cols.length > 0 && cols[0] != null) ? cols[0].ordinal() : -1;
                sb.append("{\"type\":4")
                        .append(",\"tier\":").append(pl.ordinal())
                        .append(",\"col\":").append(primaryCol)
                        .append(",\"hero_idx\":-1")
                        .append(",\"slot_idx\":1")
                        .append(",\"prior\":0.0")
                        .append('}');
            }
        } else if ("LEVEL_END_HERO".equals(phase) || "LEVEL_END_ITEM".equals(phase)) {
            List<Choosable> opts = ctrl.getPendingChoiceOptions();
            for (int i = 0; i < opts.size(); i++) {
                if (i > 0) sb.append(',');
                Choosable c = opts.get(i);
                int optType = (c instanceof HeroType) ? 0 : (c instanceof Item) ? 1 : (c instanceof Modifier) ? 2 : 3;
                int tier = c.getTier();
                int col = -1;
                float bestDelta = 0f;
                String cleanName = stripTags(c.getName());
                if (c instanceof HeroType) {
                    HeroType ht = (HeroType) c;
                    col = ht.heroCol.ordinal();
                    bestDelta = expertPriorWeight * expertHeroPriors.getOrDefault(cleanName, 0f);
                } else if (c instanceof Item) {
                    Item it = (Item) c;
                    for (Hero h : ctrl.getContext().getParty().getHeroes()) {
                        float d = ctrl.evaluateItemEquipDelta(h, it);
                        if (d > bestDelta) bestDelta = d;
                    }
                    float expPrior = expertItemPriors.getOrDefault(cleanName, 0f);
                    bestDelta = 0.35f * bestDelta + expertPriorWeight * expPrior;
                } else if (c instanceof Modifier) {
                    bestDelta = expertPriorWeight * expertModPriors.getOrDefault(cleanName, 0f);
                } else {
                    // General Choosable (0-tier tweak, right-side keyword, -1/4 tier random item, etc.)
                    bestDelta = expertPriorWeight * (c.isPositive() ? 0.15f * Math.max(0, tier) : -0.3f);
                }
                sb.append("{\"type\":").append(optType)
                        .append(",\"tier\":").append(tier)
                        .append(",\"col\":").append(col)
                        .append(",\"hero_idx\":-1")
                        .append(",\"slot_idx\":").append(c.isPositive() ? 1 : 0)
                        .append(",\"prior\":").append(bestDelta);
                appendOptionDetailJson(sb, c);
                sb
                        .append('}');
            }
        }
        sb.append(']');

        // Legal actions
        cachedLegalActions.clear();
        sb.append(",\"actions\":[");
        if ("EQUIP_PHASE".equals(phase)) {
            if (cachedEquipActions.isEmpty()) {
                rebuildEquipActions();
            }
            for (int i = 0; i < cachedEquipActions.size(); i++) {
                if (i > 0) sb.append(',');
                int[] ea = cachedEquipActions.get(i);
                if (ea[0] == 5) {
                    sb.append("{\"kind\":5,\"src_type\":3,\"src_idx\":").append(ea[1])
                            .append(",\"tgt_type\":1,\"tgt_idx\":").append(ea[2]).append('}');
                } else {
                    sb.append("{\"kind\":6,\"src_type\":0,\"src_idx\":0,\"tgt_type\":1,\"tgt_idx\":")
                            .append(ea[2]).append('}');
                }
            }
        } else
        if ("TARGETING".equals(phase)) {
            cachedLegalActions = ctrl.getLegalActions();
            for (int i = 0; i < cachedLegalActions.size(); i++) {
                if (i > 0) sb.append(',');
                HeadlessBattleController.LegalAction la = cachedLegalActions.get(i);
                int kind = la.kind.ordinal();
                int srcType = 0;
                int srcIdx = 0;
                if (la.kind == HeadlessBattleController.LegalAction.Kind.USE_DIE) {
                    srcType = 1;
                    srcIdx = heroEnts.indexOf(la.targetable.getSource());
                } else if (la.kind == HeadlessBattleController.LegalAction.Kind.CAST_ABILITY) {
                    srcType = 2;
                    srcIdx = abilityList.indexOf((Ability) la.targetable);
                }
                int tgtType = 0;
                int tgtIdx = -1;
                if (la.target != null) {
                    int hIdx = heroEnts.indexOf(la.target);
                    if (hIdx >= 0) {
                        tgtType = 1;
                        tgtIdx = hIdx;
                    } else {
                        int mIdx = monsterEnts.indexOf(la.target);
                        if (mIdx >= 0) {
                            tgtType = 2;
                            tgtIdx = mIdx;
                        }
                    }
                }
                sb.append("{\"kind\":").append(kind)
                        .append(",\"src_type\":").append(srcType)
                        .append(",\"src_idx\":").append(Math.max(0, srcIdx))
                        .append(",\"tgt_type\":").append(tgtType)
                        .append(",\"tgt_idx\":").append(tgtIdx);
                if (present != null) {
                    sb.append(",\"preview\":");
                    appendActionPreviewJson(sb, present, future, la.kind == HeadlessBattleController.LegalAction.Kind.END_TURN ? 2 : (la.kind == HeadlessBattleController.LegalAction.Kind.USE_DIE ? 0 : 1), la.targetable, la.target, heroEnts, monsterEnts);
                }
                sb.append('}');
            }
        } else if ("PARTY_SELECT".equals(phase)) {
            for (int i = 0; i < pendingPartyLayouts.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append("{\"kind\":4,\"src_type\":3,\"src_idx\":").append(i).append(",\"tgt_type\":0,\"tgt_idx\":-1}");
            }
        } else if ("LEVEL_END_HERO".equals(phase) || "LEVEL_END_ITEM".equals(phase)) {
            int nOpts = ctrl.getPendingChoiceOptions().size();
            for (int i = 0; i < nOpts; i++) {
                if (i > 0) sb.append(',');
                sb.append("{\"kind\":3,\"src_type\":3,\"src_idx\":").append(i).append(",\"tgt_type\":0,\"tgt_idx\":-1}");
            }
        }
        sb.append(']');

        sb.append('}');
        return sb.toString();
    }

    public static void appendGlobalEndTurnSummary(StringBuilder sb, Snapshot present, Snapshot future) {
        int anyDead = 0;
        int numDead = 0;
        int futureWipe = 0;
        if (present != null && future != null) {
            int aliveNow = 0;
            for (EntState hs : present.getStates(true, null)) {
                if (hs.isDead()) continue;
                aliveNow++;
                EntState fhs = future.getState(hs.getEnt());
                if (fhs != null && fhs.isDead()) {
                    numDead++;
                }
            }
            if (numDead > 0) anyDead = 1;
            if (aliveNow > 0 && numDead >= aliveNow) futureWipe = 1;
        }
        sb.append(",\"any_future_dead\":").append(anyDead);
        sb.append(",\"num_future_dead\":").append(numDead);
        sb.append(",\"future_wipe\":").append(futureWipe);
    }

    public static void appendHeroJson(StringBuilder sb, Hero h, EntState hs, EntState fhs, boolean isUsed, boolean isEquipTarget, int openSlots) {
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
        sb.append(",\"used\":").append(isUsed ? 1 : 0);
        sb.append(",\"locked\":").append(h.getDie().getState() == Die.DieState.Locked ? 1 : 0);
        int upIdx = h.getDie().getSideIndex();
        sb.append(",\"up_idx\":").append(upIdx);
        sb.append(",\"is_equip_target\":").append(isEquipTarget ? 1 : 0);
        sb.append(",\"open_slots\":").append(openSlots);

        List<Personal> personals = hs.getActivePersonals();
        int regen = 0;
        int dodge = 0;
        int keepShields = 0;
        int backRow = 0;
        for (Personal p : personals) {
            Integer rg = p.getRegen();
            if (rg != null) regen += rg;
            if (p.dodgeAttack()) dodge = 1;
            if (p.keepShields()) keepShields = 1;
            if (p.backRow()) backRow = 1;
        }
        int inPoison = fhs != null ? Math.max(0, fhs.getPoisonDamageTaken() - hs.getPoisonDamageTaken()) : 0;
        int futureBuffsDelta = fhs != null ? (fhs.numBuffs() - hs.numBuffs()) : 0;
        int stunned = hs.isStunned() ? 1 : 0;
        int cleansable = hs.hasCleansableBuffs() ? 1 : 0;

        List<EntSideState> sides = hs.getAllSideStates();
        int selfDmg = 0;
        if (!hs.isDead() && !isUsed && upIdx >= 0 && upIdx < sides.size()) {
            Eff upEff = sides.get(upIdx).getCalculatedEffect();
            if (upEff != null && upEff.getType() != EffType.空白) {
                int ev = upEff.getValue() == -999 ? 0 : Math.max(0, upEff.getValue());
                if (upEff.hasKeyword(Keyword.死亡)) {
                    selfDmg = Math.max(99, hs.getMaxHp() + hs.getShields());
                } else if (upEff.hasKeyword(Keyword.疼痛)) {
                    selfDmg = ev;
                } else if (upEff.isFriendly() && upEff.getTargetingType() == TargetingType.Self && upEff.getType() == EffType.伤害) {
                    selfDmg = ev;
                }
            }
        }
        int selfLethal = (selfDmg > 0 && !hs.isDead() && (hs.getHp() + hs.getShields() - hs.getIncomingDamage() - selfDmg) <= 0) ? 1 : 0;

        sb.append(",\"regen\":").append(regen);
        sb.append(",\"in_poison\":").append(inPoison);
        sb.append(",\"future_buffs_d\":").append(futureBuffsDelta);
        sb.append(",\"stunned\":").append(stunned);
        sb.append(",\"dodge\":").append(dodge);
        sb.append(",\"keep_shields\":").append(keepShields);
        sb.append(",\"back_row\":").append(backRow);
        sb.append(",\"cleansable\":").append(cleansable);
        sb.append(",\"self_dmg\":").append(selfDmg);
        sb.append(",\"self_lethal\":").append(selfLethal);

        // 6 sides
        String upDesc = (upIdx >= 0 && upIdx < sides.size()) ? sides.get(upIdx).describe() : "";
        sb.append(",\"up_desc\":").append(jsonStr(upDesc));
        sb.append(",\"sides\":[");
        for (int i = 0; i < sides.size(); i++) {
            if (i > 0) sb.append(',');
            appendSideEffJson(sb, sides.get(i), h.getEntType());
        }
        sb.append(']');

        // Personals / traits
        sb.append(",\"traits\":");
        appendTraitsJson(sb, personals);
        sb.append('}');
    }

    public static void appendPreviewMonsterJson(StringBuilder sb, EntState ms) {
        appendPreviewMonsterJson(sb, ms, false);
    }

    public static void appendPreviewMonsterJson(StringBuilder sb, EntState ms, boolean isReinforcement) {
        Ent m = ms.getEnt();
        sb.append("{\"hp\":").append(ms.getHp());
        sb.append(",\"max_hp\":").append(ms.getMaxHp());
        sb.append(",\"shields\":0,\"poison\":0");
        sb.append(",\"size\":").append(m.getSize().ordinal());
        sb.append(",\"dead\":0");
        sb.append(",\"imm_phys\":").append(ms.immuneToDamage(false) ? 1 : 0);
        sb.append(",\"imm_spell\":").append(ms.immuneToDamage(true) ? 1 : 0);
        sb.append(",\"trig_pip\":").append(ms.getMinTriggerPipHp());
        sb.append(",\"up_eff\":null,\"up_desc\":\"\",\"tgt_hero\":-1,\"tgt_heroes\":[],\"total_dmg\":0,\"threatens_lethal\":0,\"summon_cnt\":0,\"summon_hp\":0,\"summon_sz\":0");
        sb.append(",\"is_reinforcement\":").append(isReinforcement ? 1 : 0);
        sb.append(",\"traits\":");
        appendTraitsJson(sb, ms.getActivePersonals());
        sb.append('}');
    }

    public static void appendMonsterJson(StringBuilder sb, EntState ms, Snapshot present, Snapshot future, List<Ent> heroEnts) {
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

        // Current die side
        int upIdx = m.getDie().getSideIndex();
        List<EntSideState> sides = ms.getAllSideStates();
        EntSideState upSide = (upIdx >= 0 && upIdx < sides.size()) ? sides.get(upIdx) : null;
        Eff upEff = upSide != null ? upSide.getCalculatedEffect() : null;
        sb.append(",\"up_eff\":");
        appendEffJson(sb, upEff, upSide);
        String upDesc = upSide != null ? upSide.describe() : "";
        sb.append(",\"up_desc\":").append(jsonStr(upDesc));

        // All target hero indices from Snapshot.getAllTargeters
        List<Integer> tgtHeroes = new ArrayList<>();
        int threatensLethal = 0;
        for (int i = 0; i < heroEnts.size(); i++) {
            List<Ent> targeters = present.getAllTargeters(heroEnts.get(i), true);
            if (targeters != null && targeters.contains(m)) {
                tgtHeroes.add(i);
                if (future != null) {
                    EntState fhs = future.getState(heroEnts.get(i));
                    if (fhs != null && fhs.isDead()) {
                        threatensLethal = 1;
                    }
                }
            }
        }
        int tgtHeroIdx = tgtHeroes.isEmpty() ? -1 : tgtHeroes.get(0);
        sb.append(",\"tgt_hero\":").append(tgtHeroIdx);
        sb.append(",\"tgt_heroes\":[");
        for (int i = 0; i < tgtHeroes.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(tgtHeroes.get(i));
        }
        sb.append(']');

        int totalDmg = 0;
        int summonCnt = 0;
        int summonHp = 0;
        int summonSz = 0;
        if (upEff != null && !ms.isDead() && !ms.isFled() && !ms.isStunned()) {
            if (upEff.getType() == EffType.伤害 && !upEff.isFriendly()) {
                int ev = upEff.getValue() == -999 ? 0 : Math.max(0, upEff.getValue());
                totalDmg = ev * Math.max(1, tgtHeroes.size());
            }
            if (upEff.getType() == EffType.召唤) {
                try {
                    List<Ent> summons = upEff.getSummons();
                    if (summons != null && !summons.isEmpty()) {
                        summonCnt = summons.size();
                        Ent s0 = summons.get(0);
                        summonHp = s0.entType != null ? Math.max(0, s0.entType.hp) : 0;
                        summonSz = s0.getSize() != null ? s0.getSize().ordinal() : 0;
                    }
                } catch (Exception ignored) {
                }
            }
        }
        sb.append(",\"total_dmg\":").append(totalDmg);
        sb.append(",\"threatens_lethal\":").append(threatensLethal);
        sb.append(",\"summon_cnt\":").append(summonCnt);
        sb.append(",\"summon_hp\":").append(summonHp);
        sb.append(",\"summon_sz\":").append(summonSz);
        sb.append(",\"is_reinforcement\":0");

        // Personals / traits
        sb.append(",\"traits\":");
        appendTraitsJson(sb, ms.getActivePersonals());
        sb.append('}');
    }

    public static int resolveEffTypeOrdinal(Eff eff, EntSideState sideState) {
        if (eff == null) return 0;
        EffType et = eff.getType();
        if (et != EffType.空白) return et.ordinal();
        int base = EffType.values().length;
        String desc = sideState != null ? stripTags(sideState.describe()) : stripTags(eff.describe());
        if (desc.contains("石化")) return base;
        if (desc.contains("耗竭")) return base + 1;
        if (desc.contains("消耗") || desc.contains("单次")) return base + 2;
        if (desc.contains("物品")) return base + 3;
        if (desc.contains("诅咒")) return base + 4;
        if (desc.contains("静滞")) return base + 5;
        if (desc.contains("卡住")) return base + 6;
        if (desc.contains("失手")) return base + 7;
        if (!desc.isEmpty() && !"空白".equals(desc)) return base + 8;
        return et.ordinal();
    }

    public static void appendSideEffJson(StringBuilder sb, EntSideState ss) {
        appendSideEffJson(sb, ss, null);
    }

    public static void appendSideEffJson(StringBuilder sb, EntSideState ss, EntType entType) {
        if (ss == null) {
            sb.append("{\"t\":0,\"v\":0,\"kw\":[],\"fr\":0,\"tgt\":0,\"orig_t\":0,\"orig_v\":0,\"val\":0.0}");
            return;
        }
        Eff eff = ss.getCalculatedEffect();
        int calcOrd = resolveEffTypeOrdinal(eff, ss);
        int base = EffType.values().length;
        boolean isPetrified = (calcOrd == base);
        boolean isExerted = (calcOrd == base + 1);
        boolean isSpent = (calcOrd == base + 2);
        boolean isWeakened = (!isSpent && ss.getTotalBonus() < 0 && eff != null && eff.getType() != EffType.空白);
        int origT = 0;
        int origV = 0;
        if (isPetrified || isExerted || isWeakened) {
            Eff orig = ss.getOriginal() != null ? ss.getOriginal().getBaseEffect() : null;
            if (orig != null && orig.getType() != EffType.空白) {
                origT = orig.getType().ordinal();
                origV = orig.getValue() == -999 ? 0 : orig.getValue();
            }
        }
        if (eff == null) {
            sb.append("{\"t\":0,\"v\":0,\"kw\":[],\"fr\":0,\"tgt\":0,\"orig_t\":").append(origT).append(",\"orig_v\":").append(origV).append(",\"val\":0.0}");
            return;
        }
        EffType et = eff.getType();
        int val = (et == EffType.空白 || eff.getValue() == -999) ? 0 : eff.getValue();
        int fr = eff.isFriendly() ? 1 : 0;
        int tgt = eff.getTargetingType() != null ? eff.getTargetingType().ordinal() : 0;
        float baseVal = 0.0f;
        if (entType != null && !isPetrified && !isExerted && !isSpent && et != EffType.空白) {
            try {
                baseVal = EntSide.getValueFromEffect(eff, 1, entType, true) / 5.0f;
                if (Float.isNaN(baseVal) || Float.isInfinite(baseVal)) {
                    baseVal = 0.0f;
                }
                baseVal = Math.max(-3.0f, Math.min(5.0f, baseVal));
            } catch (Throwable ignored) {
                baseVal = 0.0f;
            }
        }
        sb.append("{\"t\":").append(calcOrd);
        sb.append(",\"v\":").append(val);
        sb.append(",\"kw\":[");
        List<Keyword> kws = eff.getKeywords();
        for (int i = 0; i < kws.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(kws.get(i).ordinal());
        }
        sb.append("],\"fr\":").append(fr);
        sb.append(",\"tgt\":").append(tgt);
        sb.append(",\"orig_t\":").append(origT);
        sb.append(",\"orig_v\":").append(origV);
        sb.append(",\"val\":").append(String.format(java.util.Locale.US, "%.4f", baseVal)).append('}');
    }

    public static void appendEffJson(StringBuilder sb, Eff eff) {
        appendEffJson(sb, eff, null);
    }

    public static void appendEffJson(StringBuilder sb, Eff eff, EntSideState sideState) {
        if (eff == null) {
            sb.append("{\"t\":0,\"v\":0,\"kw\":[],\"fr\":0,\"tgt\":0}");
            return;
        }
        EffType et = eff.getType();
        int tOrd = resolveEffTypeOrdinal(eff, sideState);
        int val = (et == EffType.空白 || eff.getValue() == -999) ? 0 : eff.getValue();
        int fr = eff.isFriendly() ? 1 : 0;
        int tgt = eff.getTargetingType() != null ? eff.getTargetingType().ordinal() : 0;
        sb.append("{\"t\":").append(tOrd);
        sb.append(",\"v\":").append(val);
        sb.append(",\"kw\":[");
        List<Keyword> kws = eff.getKeywords();
        for (int i = 0; i < kws.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(kws.get(i).ordinal());
        }
        sb.append("],\"fr\":").append(fr);
        sb.append(",\"tgt\":").append(tgt).append('}');
    }

    public static void appendAbilityEffExtras(StringBuilder sb, Eff eff) {
        Eff orF = eff != null ? eff.getOr(false) : null;
        Eff orT = eff != null ? eff.getOr(true) : null;
        Eff bonus = eff != null ? eff.getBonusUntargetedEffect() : null;
        sb.append(",\"or_f\":");
        if (orF != null) appendEffJson(sb, orF);
        else sb.append("null");
        sb.append(",\"or_t\":");
        if (orT != null) appendEffJson(sb, orT);
        else sb.append("null");
        sb.append(",\"bonus\":");
        if (bonus != null) appendEffJson(sb, bonus);
        else sb.append("null");
    }

    private static Field findPersonalValField(Class<?> cls) {
        Field cached = PERSONAL_VAL_FIELD_CACHE.get(cls);
        if (cached != null) return cached == NO_VAL_FIELD ? null : cached;
        String[] pref = {"amount", "value", "val", "num", "pips", "damage", "shield", "sides", "tier", "bonus", "level"};
        Field found = null;
        for (String name : pref) {
            Class<?> c = cls;
            while (c != null && c != Personal.class && c != Object.class) {
                try {
                    Field f = c.getDeclaredField(name);
                    Class<?> ft = f.getType();
                    if (ft == int.class || ft == Integer.class || ft == float.class || ft == Float.class) {
                        f.setAccessible(true);
                        found = f;
                        break;
                    }
                } catch (NoSuchFieldException ignored) {
                }
                c = c.getSuperclass();
            }
            if (found != null) break;
        }
        PERSONAL_VAL_FIELD_CACHE.put(cls, found != null ? found : NO_VAL_FIELD);
        return found;
    }

    public static int[] extractPersonalTuple(Personal p) {
        int id = Math.floorMod(p.getClass().getSimpleName().hashCode(), 512);
        int isTemp = (p.buff != null) ? 1 : 0;
        int turns = (p.buff == null) ? 0 : (p.buff.isInfinite() ? 99 : Math.max(0, p.buff.turns));
        int hasVal = 0;
        int val = 0;
        Integer pd = p.getPoisonDamage();
        if (pd != null) {
            hasVal = 1;
            val = pd;
        } else {
            Integer rg = p.getRegen();
            if (rg != null) {
                hasVal = 1;
                val = rg;
            } else {
                Field f = findPersonalValField(p.getClass());
                if (f != null) {
                    try {
                        Object o = f.get(p);
                        if (o instanceof Number) {
                            hasVal = 1;
                            val = Math.round(((Number) o).floatValue());
                        }
                    } catch (Exception ignored) {
                    }
                }
            }
        }
        return new int[]{id, hasVal, val, isTemp, turns};
    }

    public static void appendTraitsJson(StringBuilder sb, List<Personal> personals) {
        sb.append('[');
        if (personals != null) {
            for (int i = 0; i < personals.size(); i++) {
                if (i > 0) sb.append(',');
                int[] tup = extractPersonalTuple(personals.get(i));
                sb.append('[').append(tup[0]).append(',').append(tup[1]).append(',').append(tup[2])
                        .append(',').append(tup[3]).append(',').append(tup[4]).append(']');
            }
        }
        sb.append(']');
    }

    private static int countHeroNonBlankAndPips(EntState hs, int[] outPips) {
        int nb = 0;
        int pips = 0;
        for (EntSideState ss : hs.getAllSideStates()) {
            Eff e = ss.getCalculatedEffect();
            if (e != null && e.getType() != EffType.空白) {
                nb++;
                if (e.getValue() != -999) pips += e.getValue();
            }
        }
        outPips[0] = pips;
        return nb;
    }

    public static void appendActionPreviewJson(StringBuilder sb, Snapshot present, Snapshot future, int kind, Targetable targetable, Ent target) {
        appendActionPreviewJson(sb, present, future, kind, targetable, target, null, null);
    }

    public static void appendActionPreviewJson(StringBuilder sb, Snapshot present, Snapshot future, int kind, Targetable targetable, Ent target, List<Ent> heroEnts, List<Ent> monsterEnts) {
        if (kind == 2 || present == null) {
            int allyHpD = 0;
            int allyDies = 0;
            if (present != null && future != null) {
                for (EntState hs : present.getStates(true, null)) {
                    EntState fhs = future.getState(hs.getEnt());
                    if (fhs != null) {
                        allyHpD += Math.max(0, fhs.getHp()) - Math.max(0, hs.getHp());
                        if (!hs.isDead() && fhs.isDead()) allyDies++;
                    }
                }
            }
            sb.append("[0,0,0,").append(allyHpD).append(",0,").append(allyDies).append(",0,0,0,0,0,0,0,0,0,0]");
            if (heroEnts != null && monsterEnts != null) {
                sb.append(",\"hit_h\":[],\"hit_m\":[]");
            }
            return;
        }

        // 预览会在状态副本上真实执行命令；个别技能(如需要目标列表的战术)在无目标预览时会抛 NPE。
        // 用独立缓冲区隔离,失败时退化为全零预览,避免一个不可预览动作中断整个 step。
        StringBuilder tmp = new StringBuilder(160);
        try {
            appendActionPreviewImpl(tmp, present, future, kind, targetable, target, heroEnts, monsterEnts);
            sb.append(tmp);
        } catch (Throwable t) {
            sb.append("[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]");
            if (heroEnts != null && monsterEnts != null) {
                sb.append(",\"hit_h\":[],\"hit_m\":[]");
            }
        }
    }

    private static void appendActionPreviewImpl(StringBuilder sb, Snapshot present, Snapshot future, int kind, Targetable targetable, Ent target, List<Ent> heroEnts, List<Ent> monsterEnts) {
        Ent srcEnt = (kind == 0 && targetable != null) ? targetable.getSource() : null;
        int bSrcHp = 0, bSrcShd = 0, bSrcDead = 0, bSrcUpPip = 0, bSrcUpBlank = 1, srcUpIdx = -1;
        int bAllyHp = 0, bAllyShd = 0, bAllyDead = 0, bSidesNb = 0, bSidesPip = 0, bInc = 0, bFDead = 0;
        int bEnemyHp = 0, bEnemyDead = 0;
        int[] tmpPips = new int[1];

        for (EntState hs : present.getStates(true, null)) {
            int hp = Math.max(0, hs.getHp());
            int shd = hs.getShields();
            bAllyHp += hp;
            bAllyShd += shd;
            if (hs.isDead()) {
                bAllyDead++;
            } else {
                bSidesNb += countHeroNonBlankAndPips(hs, tmpPips);
                bSidesPip += tmpPips[0];
                if (future != null) {
                    EntState fhs = future.getState(hs.getEnt());
                    if (fhs != null) {
                        bInc += Math.max(0, fhs.getBlockableDamageTaken() - hs.getBlockableDamageTaken());
                        if (fhs.isDead()) bFDead++;
                    }
                }
            }
            if (srcEnt != null && hs.getEnt() == srcEnt) {
                bSrcHp = hp;
                bSrcShd = shd;
                bSrcDead = hs.isDead() ? 1 : 0;
                srcUpIdx = srcEnt.getDie().getSideIndex();
                List<EntSideState> sides = hs.getAllSideStates();
                if (srcUpIdx >= 0 && srcUpIdx < sides.size()) {
                    Eff e = sides.get(srcUpIdx).getCalculatedEffect();
                    if (e != null && e.getType() != EffType.空白) {
                        bSrcUpBlank = 0;
                        bSrcUpPip = e.getValue() == -999 ? 0 : e.getValue();
                    }
                }
            }
        }
        for (EntState ms : present.getStates(false, null)) {
            if (ms.isDead() || ms.isFled()) bEnemyDead++;
            else bEnemyHp += Math.max(0, ms.getHp()) + ms.getShields();
        }
        int bMana = present.getTotalMana();

        Snapshot sim = present.copy();
        List<Ent> hitEnts = null;
        if (targetable != null) {
            Command cmd = Command.create(targetable, target);
            cmd.enact(sim);
            if (cmd instanceof TargetableCommand) {
                hitEnts = ((TargetableCommand) cmd).getAllTargets();
            }
        }
        Snapshot simFuture = sim.copy();
        try {
            boolean ranEndTurn = false;
            FightLog fl = present.getFightLog();
            if (fl != null && FUTURE_COMMANDS_FIELD != null) {
                @SuppressWarnings("unchecked")
                List<Command> fCmds = (List<Command>) FUTURE_COMMANDS_FIELD.get(fl);
                if (fCmds != null) {
                    for (int ci = 0; ci < fCmds.size(); ci++) {
                        Command cmd = fCmds.get(ci);
                        Ent src = cmd.getSource();
                        if (src != null) {
                            EntState srcState = simFuture.getState(src);
                            if (srcState != null && srcState.skipTurn()) continue;
                        }
                        if (cmd instanceof EndTurnCommand) ranEndTurn = true;
                        cmd.enact(simFuture);
                    }
                }
            }
            if (!ranEndTurn) {
                simFuture.endTurn(true);
            }
        } catch (Exception ignored) {
        }

        int aSrcHp = bSrcHp, aSrcShd = bSrcShd, aSrcDead = bSrcDead;
        int aAllyHp = 0, aAllyShd = 0, aAllyDead = 0, aSidesNb = 0, aSidesPip = 0, aInc = 0, aFDead = 0;
        int aEnemyHp = 0, aEnemyDead = 0;
        int srcPipD = 0, srcBlanked = 0;

        for (EntState hs : sim.getStates(true, null)) {
            int hp = Math.max(0, hs.getHp());
            int shd = hs.getShields();
            aAllyHp += hp;
            aAllyShd += shd;
            if (hs.isDead()) {
                aAllyDead++;
            } else {
                aSidesNb += countHeroNonBlankAndPips(hs, tmpPips);
                aSidesPip += tmpPips[0];
                EntState fhs = simFuture.getState(hs.getEnt());
                if (fhs != null) {
                    aInc += Math.max(0, fhs.getBlockableDamageTaken() - hs.getBlockableDamageTaken());
                    if (fhs.isDead()) aFDead++;
                }
            }
            if (srcEnt != null && hs.getEnt() == srcEnt) {
                aSrcHp = hp;
                aSrcShd = shd;
                aSrcDead = hs.isDead() ? 1 : 0;
                List<EntSideState> sides = hs.getAllSideStates();
                if (srcUpIdx >= 0 && srcUpIdx < sides.size()) {
                    Eff e = sides.get(srcUpIdx).getCalculatedEffect();
                    int aBlank = (e == null || e.getType() == EffType.空白) ? 1 : 0;
                    if (bSrcUpBlank == 0 && aBlank == 1) srcBlanked = 1;
                    if (aBlank == 0) srcPipD = (e.getValue() == -999 ? 0 : e.getValue()) - bSrcUpPip;
                }
            }
        }
        for (EntState ms : sim.getStates(false, null)) {
            if (ms.isDead() || ms.isFled()) aEnemyDead++;
            else aEnemyHp += Math.max(0, ms.getHp()) + ms.getShields();
        }
        int aMana = sim.getTotalMana();

        int selfHpD = aSrcHp - bSrcHp;
        int selfShdD = aSrcShd - bSrcShd;
        int selfDies = (bSrcDead == 0 && aSrcDead == 1) ? 1 : 0;
        int allyHpD = aAllyHp - bAllyHp;
        int allyShdD = aAllyShd - bAllyShd;
        int allyDies = Math.max(0, aAllyDead - bAllyDead);
        int allyRevived = Math.max(0, bAllyDead - aAllyDead);
        int sidesRestored = aSidesNb - bSidesNb;
        int restoredPips = aSidesPip - bSidesPip;
        int enemyHpD = aEnemyHp - bEnemyHp;
        int enemyKills = Math.max(0, aEnemyDead - bEnemyDead);
        int incomingD = aInc - bInc;
        int futureDeadD = aFDead - bFDead;
        int manaD = aMana - bMana;

        sb.append('[').append(selfHpD).append(',').append(selfShdD).append(',').append(selfDies)
                .append(',').append(allyHpD).append(',').append(allyShdD).append(',').append(allyDies)
                .append(',').append(allyRevived).append(',').append(sidesRestored).append(',').append(restoredPips)
                .append(',').append(enemyHpD).append(',').append(enemyKills).append(',').append(incomingD)
                .append(',').append(futureDeadD).append(',').append(manaD)
                .append(',').append(srcPipD).append(',').append(srcBlanked).append(']');
        if (heroEnts != null && monsterEnts != null) {
            java.util.LinkedHashSet<Integer> hitH = new java.util.LinkedHashSet<>();
            java.util.LinkedHashSet<Integer> hitM = new java.util.LinkedHashSet<>();
            if (hitEnts != null) {
                for (Ent he : hitEnts) {
                    int hi = heroEnts.indexOf(he);
                    if (hi >= 0) {
                        hitH.add(hi);
                    } else {
                        int mi = monsterEnts.indexOf(he);
                        if (mi >= 0) hitM.add(mi);
                    }
                }
            }
            sb.append(",\"hit_h\":[");
            int c = 0;
            for (int hi : hitH) {
                if (c++ > 0) sb.append(',');
                sb.append(hi);
            }
            sb.append("],\"hit_m\":[");
            c = 0;
            for (int mi : hitM) {
                if (c++ > 0) sb.append(',');
                sb.append(mi);
            }
            sb.append(']');
        }
    }

    private static final Field AND_HAVE_ALL_FIELD;
    private static final Field FUTURE_COMMANDS_FIELD;
    static {
        Field f = null;
        try {
            f = AndChoosable.class.getDeclaredField("haveAll");
            f.setAccessible(true);
        } catch (Exception ignored) {
            f = null;
        }
        AND_HAVE_ALL_FIELD = f;
        Field fc = null;
        try {
            fc = FightLog.class.getDeclaredField("futureCommands");
            fc.setAccessible(true);
        } catch (Exception ignored) {
            fc = null;
        }
        FUTURE_COMMANDS_FIELD = fc;
    }

    @SuppressWarnings("unchecked")
    private void collectChoosableDetails(
            Choosable c,
            int depth,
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
                            collectChoosableDetails((Choosable) child, depth + 1, outHeroTypes, outTraits, outKws, outMods, outAbilities, subCounts);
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
                    collectChoosableDetails(child, depth + 1, outHeroTypes, outTraits, outKws, outMods, outAbilities, subCounts);
                }
            }
            return;
        }
        HeroType ht = null;
        if (c instanceof HeroType) {
            ht = (HeroType) c;
        } else if (c instanceof LevelupHeroChoosable) {
            ht = ((LevelupHeroChoosable) c).getHeroType();
        }
        if (ht != null) {
            subCounts[6] += 1f;
            outHeroTypes.add(ht);
            Ability ab = ht.getAbility();
            if (ab != null) outAbilities.add(ab);
            try {
                Hero dummy = ht.makeEnt();
                EntState fresh = new EntState(dummy, null, ctrl.getContext().getModifierGlobalsIncludingLinked());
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

    private static int[] extractItemModSideMask(Choosable c) {
        int[] mask = new int[6];
        if (!(c instanceof Item)) return mask;
        for (Personal p : ((Item) c).getPersonals()) {
            if (p instanceof AffectSides) {
                AffectSides as = (AffectSides) p;
                boolean hasSpecific = false;
                for (AffectSideCondition cond : as.getConditions()) {
                    if (cond instanceof SpecificSidesCondition) {
                        hasSpecific = true;
                        SpecificSidesType sst = ((SpecificSidesCondition) cond).specificSidesType;
                        if (sst != null && sst.sideIndices != null) {
                            for (int idx : sst.sideIndices) {
                                if (idx >= 0 && idx < 6) mask[idx] = 1;
                            }
                        }
                    }
                }
                if (!hasSpecific) {
                    java.util.Arrays.fill(mask, 1);
                }
            }
        }
        return mask;
    }

    private void appendOptionDetailJson(StringBuilder sb, Choosable c) {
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
        collectChoosableDetails(c, 0, heroTypes, traitHashes, kwOrds, modHashes, abilities, subCounts);

        int heroMaxHp = 0;
        List<EntSideState> heroSides = null;
        if (!heroTypes.isEmpty()) {
            try {
                Hero dummy = heroTypes.get(0).makeEnt();
                EntState fresh = new EntState(dummy, null, ctrl.getContext().getModifierGlobalsIncludingLinked());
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

        int[] modSideMask = extractItemModSideMask(c);
        sb.append(",\"mod_side_mask\":[");
        for (int i = 0; i < 6; i++) {
            if (i > 0) sb.append(',');
            sb.append(modSideMask[i]);
        }
        sb.append(']');

        sb.append(",\"sides\":[");
        if (heroSides != null) {
            for (int i = 0; i < Math.min(6, heroSides.size()); i++) {
                if (i > 0) sb.append(',');
                appendEffJson(sb, heroSides.get(i).getCalculatedEffect());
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
            int cost = 0;
            if (!isTactic) {
                if (ctrl.getPresent() != null) {
                    cost = ctrl.getPresent().getAbilityCost(ab);
                } else if (ab instanceof Spell) {
                    cost = ((Spell) ab).getBaseCost();
                }
            }
            Eff eff = ctrl.getPresent() != null ? ab.getDerivedEffects(ctrl.getPresent()) : ab.getDerivedEffects();
            sb.append(",\"ab\":{\"cost\":").append(cost)
                    .append(",\"is_tactic\":").append(isTactic ? 1 : 0)
                    .append(",\"tactic_costs\":");
            appendTacticCostVecJson(sb, ab);
            sb.append(",\"eff\":");
            appendEffJson(sb, eff);
            appendAbilityEffExtras(sb, eff);
            sb.append('}');
        } else {
            sb.append(",\"ab\":null");
        }
    }

    private static void appendTacticCostVecJson(StringBuilder sb, Ability ab) {
        TacticCostType[] allTypes = TacticCostType.values();
        int[] counts = new int[allTypes.length];
        if (ab instanceof Tactic) {
            TacticCost tc = ((Tactic) ab).debugGetTacticCost();
            if (tc != null) {
                Map<TacticCostType, Integer> amts = tc.getCostAmtsUnwise();
                if (amts != null) {
                    for (Map.Entry<TacticCostType, Integer> e : amts.entrySet()) {
                        if (e.getKey() != null && e.getValue() != null) {
                            counts[e.getKey().ordinal()] = e.getValue();
                        }
                    }
                }
            }
        }
        sb.append('[');
        for (int i = 0; i < counts.length; i++) {
            if (i > 0) sb.append(',');
            sb.append(counts[i]);
        }
        sb.append(']');
    }

    private String buildPartyLoadoutSummary() {
        if (ctrl == null || ctrl.getContext() == null || ctrl.getContext().getParty() == null) return "";
        StringBuilder sb = new StringBuilder();
        for (Hero h : ctrl.getContext().getParty().getHeroes()) {
            List<Item> its = h.getItems();
            if (its == null || its.isEmpty()) continue;
            if (sb.length() > 0) sb.append(", ");
            sb.append(stripTags(h.getName(true))).append(":[");
            for (int i = 0; i < its.size(); i++) {
                if (i > 0) sb.append('+');
                sb.append(stripTags(its.get(i).getName()));
            }
            sb.append(']');
        }
        return sb.toString();
    }

    // 导出人类可读的实体名称、骰面效果描述、动作文本以及原版游戏 SaveState 粘贴码
    private String buildTraceLabelsJson() {
        String phase = getCurrentPhaseName();
        Snapshot present = ctrl.getPresent();
        StringBuilder sb = new StringBuilder(4096);

        sb.append("{\"phase\":").append(jsonStr(phase));

        // 1. 英雄名称与当前朝上骰面效果
        sb.append(",\"hero_names\":[");
        List<String> heroSides = new ArrayList<>();
        if ("EQUIP_PHASE".equals(phase) && ctrl.getContext() != null && ctrl.getContext().getParty() != null) {
            List<Hero> pHeroes = ctrl.getContext().getParty().getHeroes();
            for (int i = 0; i < pHeroes.size(); i++) {
                if (i > 0) sb.append(',');
                Hero h = pHeroes.get(i);
                sb.append(jsonStr(h.getName(true)));
                heroSides.add("");
            }
        } else
        if (present != null) {
            List<EntState> hsList = present.getStates(true, null);
            for (int i = 0; i < hsList.size(); i++) {
                if (i > 0) sb.append(',');
                EntState hs = hsList.get(i);
                Hero h = (Hero) hs.getEnt();
                sb.append(jsonStr(h.getName(true)));
                int upIdx = h.getDie().getSideIndex();
                List<EntSideState> sides = hs.getAllSideStates();
                String desc = (upIdx >= 0 && upIdx < sides.size())
                        ? sides.get(upIdx).describe()
                        : "未知";
                heroSides.add(desc);
            }
        }
        sb.append("],\"hero_up_descs\":[");
        for (int i = 0; i < heroSides.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(heroSides.get(i)));
        }

        // 2. 怪物名称与当前意图
        sb.append("],\"monster_names\":[");
        List<String> monIntents = new ArrayList<>();
        if ("EQUIP_PHASE".equals(phase) && ctrl.getContext() != null && ctrl.getContext().getCurrentLevel() != null) {
            List<MonsterType> nextMons = ctrl.getContext().getCurrentLevel().getMonsterList();
            for (int i = 0; i < nextMons.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append(jsonStr(nextMons.get(i).makeEnt().getName(true)));
                monIntents.add("下关预览");
            }
        } else
        if (present != null) {
            List<EntState> msList = present.getStates(false, null);
            for (int i = 0; i < msList.size(); i++) {
                if (i > 0) sb.append(',');
                EntState ms = msList.get(i);
                Ent m = ms.getEnt();
                sb.append(jsonStr(m.getName(true)));
                int upIdx = m.getDie().getSideIndex();
                List<EntSideState> sides = ms.getAllSideStates();
                String desc = (upIdx >= 0 && upIdx < sides.size())
                        ? sides.get(upIdx).describe()
                        : "未知";
                monIntents.add(desc);
            }
            List<Monster> reinf = present.getReinforcements();
            if (reinf != null) {
                for (int i = 0; i < reinf.size(); i++) {
                    if (!msList.isEmpty() || i > 0) sb.append(',');
                    sb.append(jsonStr("[增援] " + reinf.get(i).getName(true)));
                    monIntents.add("增援待命");
                }
            }
        }
        sb.append("],\"monster_intents\":[");
        for (int i = 0; i < monIntents.size(); i++) {
            if (i > 0) sb.append(',');
            sb.append(jsonStr(monIntents.get(i)));
        }

        // 3. 合法动作、队伍选择或战后选项文本
        sb.append("],\"action_descs\":[");
        if ("EQUIP_PHASE".equals(phase)) {
            if (cachedEquipDescs.isEmpty()) {
                rebuildEquipActions();
            }
            for (int i = 0; i < cachedEquipDescs.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append(jsonStr(cachedEquipDescs.get(i)));
            }
        } else
        if ("PARTY_SELECT".equals(phase)) {
            for (int i = 0; i < pendingPartyLayouts.size(); i++) {
                if (i > 0) sb.append(',');
                PartyLayoutType pl = pendingPartyLayouts.get(i);
                HeroCol[] cols = pl.getColsInstance();
                StringBuilder cs = new StringBuilder();
                if (cols != null) {
                    for (int j = 0; j < cols.length; j++) {
                        if (j > 0) cs.append('/');
                        cs.append(cols[j] != null ? cols[j].name() : "随机");
                    }
                }
                sb.append(jsonStr("队伍: " + pl.name() + " [" + cs + "]"));
            }
        } else if ("TARGETING".equals(phase)) {
            if (cachedLegalActions.isEmpty()) {
                cachedLegalActions = ctrl.getLegalActions();
            }
            for (int i = 0; i < cachedLegalActions.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append(jsonStr(cachedLegalActions.get(i).toString()));
            }
        } else if ("PARTY_SELECT".equals(phase)) {
            for (int i = 0; i < pendingPartyLayouts.size(); i++) {
                if (i > 0) sb.append(',');
                sb.append("{\"kind\":4,\"src_type\":3,\"src_idx\":").append(i).append(",\"tgt_type\":0,\"tgt_idx\":-1}");
            }
        } else if ("LEVEL_END_HERO".equals(phase) || "LEVEL_END_ITEM".equals(phase)) {
            List<Choosable> opts = ctrl.getPendingChoiceOptions();
            for (int i = 0; i < opts.size(); i++) {
                if (i > 0) sb.append(',');
                Choosable c = opts.get(i);
                sb.append(jsonStr(c.getName() + " (T" + c.getTier() + ") - " + c.describe()));
            }
        }
        sb.append(']');

        // 3.5 可用技能名称（法术/战术标题，与 abilities 顺序一致）
        sb.append(",\"ability_names\":[");
        if (present != null && ("ROLLING".equals(phase) || "TARGETING".equals(phase))) {
            List<TP<Ability, Boolean>> abilities = SpellUtils.getAvailableSpells(present);
            int aIdx = 0;
            for (TP<Ability, Boolean> tp : abilities) {
                Ability ab = tp.a;
                if (!present.isAbilityAvailable(ab)) continue;
                if (aIdx > 0) sb.append(',');
                aIdx++;
                String tag = (ab instanceof Tactic) ? "[战术]" : "[法术]";
                sb.append(jsonStr(tag + ab.getTitle()));
            }
        }
        sb.append(']');

        // 4. 原版游戏 SaveState 粘贴导入码（可用于在游戏内 Paste 复现或接管该场面）
        String pasteStr = "";
        try {
            if (ctrl.getContext() != null && ctrl.getFightLog() != null && !ctrl.hasPendingChoices()) {
                SaveState ss = new SaveState(
                        ctrl.getContext(),
                        ctrl.getFightLog().serialiseCommands(),
                        ctrl.getFightLog().serialiseSides(),
                        new ArrayList<>()
                );
                pasteStr = ss.getSaveString();
            }
        } catch (Exception ignored) {
            pasteStr = "";
        }
        sb.append(",\"paste_str\":").append(jsonStr(pasteStr));
        sb.append('}');
        return sb.toString();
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
                    if (c < 0x20) {
                        out.append(String.format("\\u%04x", (int) c));
                    } else {
                        out.append(c);
                    }
            }
        }
        out.append('"');
        return out.toString();
    }

    // --- Minimal zero-dependency JSON field extractors ---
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
        try {
            return Integer.parseInt(json.substring(start, end));
        } catch (Exception e) {
            return def;
        }
    }

    private static long extractLong(String json, String key, long def) {
        String pat = "\"" + key + "\":";
        int idx = json.indexOf(pat);
        if (idx < 0) return def;
        int start = idx + pat.length();
        int end = start;
        while (end < json.length() && (Character.isDigit(json.charAt(end)) || json.charAt(end) == '-')) end++;
        try {
            return Long.parseLong(json.substring(start, end));
        } catch (Exception e) {
            return def;
        }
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
