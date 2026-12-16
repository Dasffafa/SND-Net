import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.group.PartyLayoutType;
import com.tann.dice.gameplay.content.item.Item;
import com.tann.dice.gameplay.content.item.ItemLib;
import com.tann.dice.gameplay.effect.eff.EffType;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.phase.levelEndPhase.rewardPhase.decisionPhase.choice.choosable.Choosable;
import java.util.List;
import java.util.Random;

public class HeadlessRunTest {
    public static void main(String[] args) throws Exception {
        HeadlessBattleController.initOnce();
        try {
            // 1. Verify die-face value delta for sample items on a 5-hero party
            HeadlessBattleController evalCtrl = new HeadlessBattleController(7L);
            evalCtrl.startClassicRun(2, PartyLayoutType.基础); // Classic Normal (index 2 = 普通)
            System.out.println("=== MODIFIER SPACE CHECK ===");
            System.out.println("Active modifiers in Normal mode: " + evalCtrl.getActiveModifiers().size());

            System.out.println("\n=== ITEM EQUIP DIE-FACE DELTA EVALUATION ===");
            List<Hero> heroes = evalCtrl.getContext().getParty().getHeroes();
            List<Item> allItems = ItemLib.getMasterCopy();
            int shown = 0;
            for (Item it : allItems) {
                if (it.isPotion() || it.isMissingno() || it.getTier() < 1) continue;
                StringBuilder sb = new StringBuilder();
                sb.append("Item [").append(it.getName(true)).append("] (tier=").append(it.getTier()).append("): ");
                boolean any = false;
                for (Hero h : heroes) {
                    float d = evalCtrl.evaluateItemEquipDelta(h, it);
                    if (Float.isFinite(d)) {
                        sb.append(h.getName(true)).append("=").append(String.format("%.2f", d)).append(" ");
                        any = true;
                    }
                }
                if (any) {
                    System.out.println("  " + sb);
                    if (++shown >= 8) break;
                }
            }

            // 2. Run 20 full Classic Normal runs (up to Level 20)
            System.out.println("\n=== FULL RUN PROGRESSION TEST (20 runs) ===");
            Random rng = new Random(123L);
            int maxLevelReached = 0;
            int totalChoicesMade = 0;
            int totalBattlesFought = 0;
            int runWins = 0;
            long t0 = System.nanoTime();

            for (int r = 0; r < 20; r++) {
                HeadlessBattleController ctrl = new HeadlessBattleController(500L + r);
                ctrl.startClassicRun(2, PartyLayoutType.基础); // Classic Normal
                int runGuard = 0;
                while (!ctrl.isRunEnded() && runGuard++ < 30) {
                    int lvl = ctrl.getContext().getCurrentLevelNumber();
                    if (lvl > maxLevelReached) maxLevelReached = lvl;
                    totalBattlesFought++;

                    // Fight current level
                    int stepGuard = 0;
                    while (!ctrl.isBattleOver() && stepGuard++ < 300) {
                        // Simple smart-ish greedy: keep non-blank sides on 2 rerolls at turn start
                        if (ctrl.getRerollsRemaining() > 0 && stepGuard == 1) {
                            List<EntState> alive = ctrl.getPresent().getAliveHeroStates();
                            boolean[] locks = new boolean[alive.size()];
                            for (int i = 0; i < alive.size(); i++) {
                                locks[i] = alive.get(i).getEnt().getDie().getCurrentSide()
                                        .getBaseEffect().getType() != EffType.空白;
                            }
                            ctrl.rerollHeroes(locks);
                        }
                        List<HeadlessBattleController.LegalAction> legal = ctrl.getLegalActions();
                        HeadlessBattleController.LegalAction act = legal.size() > 1
                                ? legal.get(rng.nextInt(legal.size() - 1))
                                : legal.get(0);
                        ctrl.stepAction(act);
                    }

                    ctrl.advanceAfterBattle();
                    while (!ctrl.isRunEnded() && ctrl.hasPendingChoices()) {
                        List<Integer> codes = ctrl.getLegalDecisionActionCodes();
                        ctrl.chooseOption(codes.isEmpty() ? 0 : rng.nextInt(codes.size()));
                        totalChoicesMade++;
                    }
                }
                if (ctrl.isRunVictory()) runWins++;
            }
            long ms = Math.max(1L, (System.nanoTime() - t0) / 1_000_000L);
            System.out.printf("Runs: 20 | Battles fought: %d | Choices made: %d | Max Level: %d/20 | Run Wins: %d | Elapsed: %d ms%n",
                    totalBattlesFought, totalChoicesMade, maxLevelReached, runWins, ms);
        } finally {
            HeadlessBattleController.shutdown();
        }
    }
}
