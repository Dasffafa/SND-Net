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
import com.tann.dice.gameplay.content.ent.Hero;
import com.tann.dice.gameplay.content.ent.Monster;
import com.tann.dice.gameplay.content.ent.type.MonsterType;
import com.tann.dice.gameplay.content.ent.type.lib.HeroTypeLib;
import com.tann.dice.gameplay.content.ent.type.lib.MonsterTypeLib;
import com.tann.dice.gameplay.content.gen.pipe.PipeUtils;
import com.tann.dice.gameplay.content.item.ItemLib;
import com.tann.dice.gameplay.context.DungeonContext;
import com.tann.dice.gameplay.context.config.ContextConfig;
import com.tann.dice.gameplay.effect.eff.Eff;
import com.tann.dice.gameplay.effect.eff.keyword.KUtils;
import com.tann.dice.gameplay.effect.targetable.ability.AbilityUtils;
import com.tann.dice.gameplay.fightLog.EntSideState;
import com.tann.dice.gameplay.fightLog.EntState;
import com.tann.dice.gameplay.fightLog.FightLog;
import com.tann.dice.gameplay.fightLog.Snapshot;
import com.tann.dice.gameplay.mode.Mode;
import com.tann.dice.gameplay.modifier.ModifierLib;
import com.tann.dice.gameplay.progress.MasterStats;
import com.tann.dice.gameplay.save.settings.Settings;
import com.tann.dice.platform.control.Control;
import com.tann.dice.platform.control.desktop.ItchControl;
import com.tann.dice.statics.bullet.BulletStuff;
import com.tann.dice.util.Colours;
import com.tann.dice.util.Draw;
import com.tann.dice.util.ui.TextWriter;
import java.lang.reflect.Field;
import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.List;
import sun.misc.Unsafe;

public class HeadlessSmokeTest {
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

        Main.atlas = buildHeadlessAtlas("/home/thecatist/thecatist/snd/2d/atlas_image.atlas", dummyTex, fallback, unsafe);
        Main.atlas_big = buildHeadlessAtlas("/home/thecatist/thecatist/snd/2dBig/atlas_image.atlas", dummyTex, fallback, unsafe);
        Main.atlas_3d = Main.atlas;
    }

    private static void initEngine() throws Exception {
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
    }

    public static void main(String[] args) throws Exception {
        HeadlessMain main = new HeadlessMain(new ItchControl());
        HeadlessApplicationConfiguration cfg = new HeadlessApplicationConfiguration();
        HeadlessApplication app = new HeadlessApplication(main, cfg);
        try {
            long t0 = System.nanoTime();
            initEngine();
            main.masterStats.init();
            long tInitMs = (System.nanoTime() - t0) / 1_000_000L;

            ContextConfig classicNormal = Mode.CLASSIC.getConfigs().get(1);
            DungeonContext ctx = classicNormal.makeContext();
            List<Hero> heroes = ctx.getParty().getHeroes();
            List<Monster> monsters = new ArrayList<>();
            for (MonsterType mt : ctx.getCurrentLevel().getMonsterList()) {
                monsters.add(mt.makeEnt());
            }

            FightLog fl = new FightLog(ctx);
            fl.resetForNewFight();
            fl.setup(heroes, monsters);
            fl.instantCatchup();

            Snapshot snap = fl.getSnapshot(FightLog.Temporality.Present);
            System.out.println("Init took: " + tInitMs + " ms");
            System.out.println("Level: " + ctx.getCurrentLevelNumber() + "/" + ctx.getTotalLength()
                    + " | Turn: " + snap.getTurn()
                    + " | Mana: " + snap.getTotalMana() + "/" + snap.getMaxMana());
            System.out.println("--- HEROES (" + snap.getAliveHeroStates().size() + ") ---");
            for (EntState hs : snap.getAliveHeroStates()) {
                StringBuilder sb = new StringBuilder();
                sb.append(hs.getEnt().getName(true))
                  .append(" HP=").append(hs.getHp()).append("/").append(hs.getMaxHp())
                  .append(" Sides=[");
                List<EntSideState> sides = hs.getAllSideStates();
                for (int i = 0; i < sides.size(); i++) {
                    Eff eff = sides.get(i).getCalculatedEffect();
                    if (i > 0) sb.append(", ");
                    sb.append(eff.getType()).append("(").append(eff.getValue()).append(")");
                }
                sb.append("]");
                System.out.println(sb);
            }
            System.out.println("--- MONSTERS (" + snap.getAliveMonsterStates().size() + ") ---");
            for (EntState ms : snap.getAliveMonsterStates()) {
                StringBuilder sb = new StringBuilder();
                sb.append(ms.getEnt().getName(true))
                  .append(" HP=").append(ms.getHp()).append("/").append(ms.getMaxHp())
                  .append(" Sides=[");
                List<EntSideState> sides = ms.getAllSideStates();
                for (int i = 0; i < sides.size(); i++) {
                    Eff eff = sides.get(i).getCalculatedEffect();
                    if (i > 0) sb.append(", ");
                    sb.append(eff.getType()).append("(").append(eff.getValue()).append(")");
                }
                sb.append("]");
                System.out.println(sb);
            }
        } finally {
            app.exit();
        }
    }
}
