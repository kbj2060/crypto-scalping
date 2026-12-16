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

    // 주문 잠금(Rust lib.rs guard 가 부른다): 지문·얼굴 또는 화면 잠금(PIN·패턴)을 통과해야 unlocked. 앱이 뒤로 가면 Rust 가 lock() 을 부른다.
    // 확인 창의 콜백이 추상 클래스라 Rust(JNI)만으로는 못 받는다 -- 그래서 이 몇 줄만 Java. 안드로이드 11(API 30) 아래는 열지 않는다(잠긴 채).
    private volatile boolean unlocked;
    public boolean isUnlocked() { return unlocked; }
    public void lock() { unlocked = false; }
    public void unlock() {
        if (android.os.Build.VERSION.SDK_INT < 30) return;
        runOnUiThread(() -> new android.hardware.biometrics.BiometricPrompt.Builder(this)
            .setTitle("주문 잠금 해제")
            .setAllowedAuthenticators(android.hardware.biometrics.BiometricManager.Authenticators.BIOMETRIC_STRONG | android.hardware.biometrics.BiometricManager.Authenticators.DEVICE_CREDENTIAL)
            .build()
            .authenticate(new android.os.CancellationSignal(), getMainExecutor(), new android.hardware.biometrics.BiometricPrompt.AuthenticationCallback() {
                @Override public void onAuthenticationSucceeded(android.hardware.biometrics.BiometricPrompt.AuthenticationResult r) { unlocked = true; }
            }));
    }

    // 12-14 지지·저항 알림 상주 서비스(AlertService) 켜기 -- Rust(lib.rs alerts)가 앱 시작 때 주소·머리를 넘긴다. 알림 권한(13+)은 처음 한 번 묻는다.
    public void startAlerts(String api, String hdr) {
        runOnUiThread(() -> {
            if (android.os.Build.VERSION.SDK_INT >= 33 && checkSelfPermission(android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED)
                requestPermissions(new String[] { android.Manifest.permission.POST_NOTIFICATIONS }, 7);
            try { AlertService.start(this, api, hdr); } catch (Exception e) { /* 켜기 실패 = 알림 없이 앱은 그대로 */ }
        });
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

    // 12-16 «앱이 안 열림»: winit 은 화면이 닫혀도(Destroy) 루프를 안 끝내 super.onDestroy 가 메인 스레드를 영원히 세우고, 루프는 프로세스당 한 번만 만들 수 있다
    // → 화면이 닫히면 이 프로세스를 끝낸다(다음에 열면 새로 시작). 알림은 :alerts 프로세스라 계속 돈다. super 를 부르면 거기서 멈추므로 부르지 않는다
    @Override
    protected void onDestroy() {
        android.os.Process.killProcess(android.os.Process.myPid());
    }
}
