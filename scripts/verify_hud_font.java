import com.badlogic.gdx.backends.headless.HeadlessApplication;
import com.badlogic.gdx.backends.headless.HeadlessApplicationConfiguration;
import com.badlogic.gdx.graphics.g2d.BitmapFont.BitmapFontData;
import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.graphics.g2d.BitmapFont.Glyph;
import com.badlogic.gdx.utils.Array;
import java.io.File;

public final class verify_hud_font {
    public static void main(String[] args) throws Exception {
        HeadlessApplicationConfiguration config = new HeadlessApplicationConfiguration();
        config.preferencesDirectory = new File("build/font-verify-prefs").getAbsolutePath() + File.separator;
        HeadlessApplication app = new HeadlessApplication(new com.badlogic.gdx.ApplicationAdapter() {
            @Override
            public void create() {
                try {
                    BitmapFontData data = new BitmapFontData(
                            Gdx.files.internal("build/hud-font/fusion_pixel_10px.fnt"), false);
                    for (char c : "中文建议锁定造成".toCharArray()) {
                        Glyph glyph = data.getGlyph(c);
                        if (glyph == null || glyph.width <= 0 || glyph.height <= 0) {
                            throw new AssertionError("Missing drawable glyph: " + c);
                        }
                        System.out.println(c + " -> page " + glyph.page + ", " + glyph.width + "x" + glyph.height);
                    }
                    System.out.println("Parsed " + data.getImagePaths().length + " atlas pages; all requested glyphs are drawable.");
                } catch (Throwable t) {
                    t.printStackTrace();
                    System.exit(1);
                } finally {
                    Gdx.app.exit();
                }
            }
        }, config);
    }
}
