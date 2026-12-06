package dev.tradingroom.m0;

import android.os.Bundle;
import android.view.View;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import com.google.androidgamesdk.GameActivity;

// Thin Java layer; push, widget and biometric code will hang off this class later. All UI is Rust (libmain.so).
public class MainActivity extends GameActivity {
    static {
        System.loadLibrary("main");
    }

    // 안드로이드 15+ 는 앱을 시스템 줄(상태 표시줄 · 아래 3단추/제스처 줄 · 카메라 구멍) 밑까지 깐다 -- 그 만큼 안쪽으로 들여 Rust 화면이 가려지지 않게 한다.
    // 들인 자리는 창 바탕색(themes.xml · 앱 바탕과 같은 색)이 보인다. Rust 쪽은 여백 0 으로 그린다(lib.rs TOP·BOTTOM).
    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        View v = findViewById(android.R.id.content);
        ViewCompat.setOnApplyWindowInsetsListener(v, (view, insets) -> {
            Insets s = insets.getInsets(WindowInsetsCompat.Type.systemBars() | WindowInsetsCompat.Type.displayCutout());
            view.setPadding(s.left, s.top, s.right, s.bottom);
            return WindowInsetsCompat.CONSUMED;
        });
    }
}
