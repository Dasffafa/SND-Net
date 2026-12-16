import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.group.PartyLayoutType;
import com.tann.dice.gameplay.content.item.Item;
import com.tann.dice.gameplay.content.item.ItemLib;
import com.tann.dice.gameplay.context.DungeonContext;
import com.tann.dice.gameplay.modifier.ModifierLib;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.challenge.ChallengePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.challenge.ChallengeReward;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.challenge.ChallengeType;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.ChoicePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.ChoiceType;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.Choosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.special.SkipChoosable;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.misc.HeroChangePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.misc.ItemCombinePhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.misc.PositionSwapPhase;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.trade.TradePhase;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Deterministic unit tests for HeadlessBattleController event phases & ChoiceStyles.
 */
public class EventPhaseTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError("EventPhaseTest failed: " + msg);
    }

    private static HeadlessBattleController newReadyCtrl(long seed) {
        HeadlessBattleController ctrl = new HeadlessBattleController(seed);
        ctrl.startClassicRun(2, PartyLayoutType.基础);
        return ctrl;
    }

    private static void testTradePhase() {
        HeadlessBattleController ctrl = newReadyCtrl(101L);
        DungeonContext ctx = ctrl.getContext();
        Item reward = ItemLib.byName("箭矢");
        check(reward != null && !reward.isMissingno(), "Arrow item should exist");

        // Decline
        ctrl.enqueueDecisionPhase(new TradePhase(Collections.singletonList(reward)));
        check(ctrl.getLegalDecisionActionCodes().equals(Arrays.asList(-10, -11)), "Trade codes");
        ctrl.stepDecisionRaw(1); // Decline (-11)
        check(!ctx.getParty().getItems().contains(reward), "Decline trade should not grant item");

        // Accept
        ctrl.enqueueDecisionPhase(new TradePhase(Collections.singletonList(reward)));
        ctrl.stepDecisionRaw(0); // Accept (-10)
        check(ctx.getParty().getItems().contains(reward), "Accept trade should grant item");
    }

    private static void testChallengePhase() {
        HeadlessBattleController ctrl = newReadyCtrl(102L);
        DungeonContext ctx = ctrl.getContext();
        int beforeMons = ctx.getCurrentLevel().getMonsterList().size();
        Item reward = ItemLib.byName("箭矢");
        ChallengeType ct = new ChallengeType(Collections.singletonList("老鼠"));
        ChallengeReward cr = new ChallengeReward(Collections.singletonList(reward));

        // Decline
        ctrl.enqueueDecisionPhase(new ChallengePhase(ct, cr));
        ctrl.stepDecisionRaw(1);
        check(ctx.getCurrentLevel().getMonsterList().size() == beforeMons, "Decline challenge keeps monsters");
        check(!ctx.getParty().getItems().contains(reward), "Decline challenge grants no reward");

        // Accept
        ctrl.enqueueDecisionPhase(new ChallengePhase(ct, cr));
        ctrl.stepDecisionRaw(0);
        check(ctx.getCurrentLevel().getMonsterList().size() == beforeMons + 1, "Accept challenge adds monster");
        check(ctx.getParty().getItems().contains(reward), "Accept challenge grants reward");
    }

    private static void testItemCombinePhase() {
        HeadlessBattleController ctrl = newReadyCtrl(103L);
        DungeonContext ctx = ctrl.getContext();
        List<Item> all = ItemLib.getMasterCopy();
        Item t1a = null, t1b = null;
        for (Item it : all) {
            if (!it.isMissingno() && !it.isPotion() && it.getTier() == 1) {
                if (t1a == null) t1a = it;
                else if (t1b == null && it != t1a) { t1b = it; break; }
            }
        }
        check(t1a != null && t1b != null, "Two tier-1 items exist");
        ctx.getParty().addItem(t1a);
        ctx.getParty().addItem(t1b);

        ItemCombinePhase icp = new ItemCombinePhase(ItemCombinePhase.CombineType.ZeroToThreeToSingle);
        ctrl.enqueueDecisionPhase(icp);
        check(ctrl.hasPendingChoices(), "ItemCombinePhase should be enqueued when items match");
        HeadlessBattleController.PendingDecision pd = ctrl.getCurrentDecision();
        int toLoseCount = pd.combineToLose.size();
        int itemsBefore = ctx.getParty().getItems().size();
        ctrl.stepDecisionRaw(0); // Accept (-10)
        check(ctx.getParty().getItems().size() == itemsBefore - toLoseCount + 1,
                "Combine discards " + toLoseCount + " and grants 1 item");
        check(!ctx.getParty().getItems().contains(t1a) && !ctx.getParty().getItems().contains(t1b),
                "Combined items removed from party");

        // Queue refresh test: preceding ChoicePhase grants a 3rd tier-1 item before ItemCombinePhase runs
        Item t1c = null;
        for (Item it : all) {
            if (!it.isMissingno() && !it.isPotion() && it.getTier() == 1 && it != t1a && it != t1b) {
                t1c = it;
                break;
            }
        }
        if (t1c != null) {
            HeadlessBattleController ctrl2 = newReadyCtrl(107L);
            DungeonContext ctx2 = ctrl2.getContext();
            ctx2.getParty().addItem(t1a);
            ctx2.getParty().addItem(t1b);
            ctrl2.enqueueDecisionPhase(new ChoicePhase(
                    new ChoiceType(ChoiceType.ChoiceStyle.Optional, 1),
                    Arrays.<Choosable>asList(t1c, new SkipChoosable())));
            ctrl2.enqueueDecisionPhase(new ItemCombinePhase(ItemCombinePhase.CombineType.ZeroToThreeToSingle));
            ctrl2.stepDecisionRaw(0); // Accept ChoicePhase -> adds t1c
            check(ctrl2.hasPendingChoices(), "ItemCombinePhase remains in queue");
            HeadlessBattleController.PendingDecision refreshed = ctrl2.getCurrentDecision();
            check(refreshed.combineToLose != null && refreshed.combineToLose.size() == 3,
                    "ItemCombinePhase recomputes combineToLose after preceding inventory change");
            ctrl2.stepDecisionRaw(0); // Accept combine -> discards all 3, grants 1
            check(ctx2.getParty().getItems().size() == 1, "Refreshed combine discards 3 and grants 1");
        }
    }

    private static void testPositionSwapPhase() {
        HeadlessBattleController ctrl = newReadyCtrl(104L);
        DungeonContext ctx = ctrl.getContext();
        Hero h0 = ctx.getParty().getHeroes().get(0);
        Hero h2 = ctx.getParty().getHeroes().get(2);

        ctrl.enqueueDecisionPhase(new PositionSwapPhase(0, 2));
        ctrl.stepDecisionRaw(1); // Decline
        check(ctx.getParty().getHeroes().get(0) == h0 && ctx.getParty().getHeroes().get(2) == h2,
                "Decline swap keeps hero positions");

        ctrl.enqueueDecisionPhase(new PositionSwapPhase(0, 2));
        ctrl.stepDecisionRaw(0); // Accept
        check(ctx.getParty().getHeroes().get(0) == h2 && ctx.getParty().getHeroes().get(2) == h0,
                "Accept swap exchanges hero 0 and hero 2");
    }

    private static void testHeroChangePhase() {
        HeadlessBattleController ctrl = newReadyCtrl(105L);
        DungeonContext ctx = ctrl.getContext();
        Hero h0 = ctx.getParty().getHeroes().get(0);
        String oldTypeName = h0.getHeroType().getName(false);

        ctrl.enqueueDecisionPhase(new HeroChangePhase(0, HeroChangePhase.HeroRerollType.BASIC));
        ctrl.stepDecisionRaw(0); // Accept
        check(!oldTypeName.equals(h0.getHeroType().getName(false)),
                "Accept HeroChangePhase changes hero type");
    }

    private static void testPointBuyAndOptional() {
        HeadlessBattleController ctrl = newReadyCtrl(106L);
        DungeonContext ctx = ctrl.getContext();
        // PointBuy with v = -3 and curses of tier -1, -2, -5: picking -5 must be blocked (exceeds 1.5 * -3 = -4.5)
        Choosable c1 = ModifierLib.byName("top.疼痛");
        Choosable c2 = ModifierLib.byName("滑溜骰子^1");
        Choosable c5 = ModifierLib.byName("怪物护盾^2");
        if (c1 != null && c2 != null && c5 != null) {
            List<Choosable> opts = Arrays.asList(c1, c2, c5);
            ChoiceType ct = new ChoiceType(ChoiceType.ChoiceStyle.PointBuy, -3);
            ctrl.enqueueDecisionPhase(new ChoicePhase(ct, opts));
            List<Integer> codes = ctrl.getLegalDecisionActionCodes();
            check(!codes.contains(-20), "PointBuy cannot confirm empty selection");
            for (int code : codes) {
                if (code >= 0) {
                    check(HeadlessBattleController.isValidPointBuySum(opts.get(code).getTier(), -3, true)
                            || opts.get(code).getTier() >= -4, "No unreachable PointBuy option");
                }
            }
            ctrl.stepDecisionRaw(0);
        }

        // Optional with SkipChoosable
        Item bonus = ItemLib.byName("箭矢");
        ChoiceType optCt = new ChoiceType(ChoiceType.ChoiceStyle.Optional, 1);
        ctrl.enqueueDecisionPhase(new ChoicePhase(optCt, Arrays.asList(bonus, new SkipChoosable())));
        int before = ctx.getParty().getItems().size();
        ctrl.stepDecisionRaw(0); // Accept
        check(ctx.getParty().getItems().size() == before + 1, "Optional accept skips SkipChoosable and grants item");
    }

    public static void main(String[] args) throws Exception {
        HeadlessBattleController.initOnce();
        boolean ok = false;
        try {
            testTradePhase();
            testChallengePhase();
            testItemCombinePhase();
            testPositionSwapPhase();
            testHeroChangePhase();
            testPointBuyAndOptional();
            System.out.println("EVENT_PHASE_TEST_OK");
            ok = true;
        } catch (Throwable t) {
            t.printStackTrace();
        } finally {
            System.exit(ok ? 0 : 1);
        }
    }
}
