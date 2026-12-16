package dev.tradingroom.m0;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import org.json.JSONArray;
import org.json.JSONObject;

// 12-14 지지·저항 알림(텔레그램 대신): 상주 서비스가 서버 /api/app-alerts 를 긴 대기(25초)로 이어 물어 새 줄마다 휴대폰 알림.
// 주소·머리(접속 토큰)는 Rust 가 실행 때 넘긴다(MainActivity.startAlerts) → 서비스가 앱 저장에 적어 두고 다시 살아날 때 읽는다.
// 처음 붙을 때는 마지막 번호만 받아 둔다(지난 알림을 쏟지 않음). 실패 = 15초 쉬고 다시.
// ponytail: 깨우기 잠금(wake lock) 없음 -- 화면이 꺼진 깊은 절전(Doze)에서는 답이 늦게 올 수 있다(FCM 으로 가면 해결). 휴대폰 재부팅 뒤엔 앱을 한 번 열어야 다시 돈다.
public class AlertService extends Service {
    static final String PREF = "alerts", CH_LINK = "link", CH_SR = "sr";
    private volatile boolean stop;

    static void start(Context c, String api, String hdr) {
        c.startForegroundService(new Intent(c, AlertService.class).putExtra("api", api).putExtra("hdr", hdr));
    }

    @Override public IBinder onBind(Intent i) { return null; }

    @Override public void onCreate() {
        super.onCreate();
        NotificationManager nm = getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel(CH_LINK, "알림 대기", NotificationManager.IMPORTANCE_MIN));
        nm.createNotificationChannel(new NotificationChannel(CH_SR, "지지·저항", NotificationManager.IMPORTANCE_HIGH));
        Notification n = new Notification.Builder(this, CH_LINK).setSmallIcon(android.R.drawable.stat_notify_sync_noanim)
            .setContentTitle("트레이딩룸 알림 대기 중").setContentIntent(open()).setOngoing(true).build();
        if (Build.VERSION.SDK_INT >= 34) startForeground(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE); else startForeground(1, n);
        new Thread(this::loop, "alerts").start();
    }

    @Override public int onStartCommand(Intent i, int f, int id) {
        if (i != null && i.hasExtra("api")) // 저장은 이 프로세스만 읽고 쓴다(두 프로세스가 같은 파일을 쓰면 since 를 덮는다)
            getSharedPreferences(PREF, MODE_PRIVATE).edit().putString("api", i.getStringExtra("api")).putString("hdr", i.getStringExtra("hdr")).apply();
        return START_STICKY;
    }
    @Override public void onDestroy() { stop = true; super.onDestroy(); }

    private PendingIntent open() {
        return PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE);
    }

    private void loop() {
        SharedPreferences p = getSharedPreferences(PREF, MODE_PRIVATE);
        long since = p.getLong("since", -1);
        while (!stop) {
            try {
                String api = p.getString("api", "");
                if (api.isEmpty()) { Thread.sleep(15000); continue; }
                JSONObject o = get(api + "/api/app-alerts" + (since < 0 ? "" : "?since=" + since + "&wait=25"), p.getString("hdr", ""));
                if (since < 0) since = o.getLong("last");
                JSONArray a = o.getJSONArray("items");
                for (int k = 0; k < a.length(); k++) {
                    JSONObject r = a.getJSONObject(k);
                    long id = r.getLong("id");
                    getSystemService(NotificationManager.class).notify((int) (id % 1_000_000_000L), new Notification.Builder(this, CH_SR)
                        .setSmallIcon(android.R.drawable.stat_notify_chat).setContentTitle(r.optString("title")).setContentText(r.optString("body"))
                        .setStyle(new Notification.BigTextStyle().bigText(r.optString("body"))).setWhen(r.optLong("id")).setShowWhen(true)
                        .setContentIntent(open()).setAutoCancel(true).build());
                    since = Math.max(since, id);
                }
                p.edit().putLong("since", since).apply();
            } catch (Exception e) {
                try { Thread.sleep(15000); } catch (InterruptedException x) { return; }
            }
        }
    }

    /** GET → JSON. 머리 = «이름: 값; 이름: 값»(glue.rs RTAPP_HDR 와 같은 모양) */
    private static JSONObject get(String url, String hdr) throws Exception {
        HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
        c.setConnectTimeout(15000);
        c.setReadTimeout(45000);
        for (String kv : hdr.split(";")) { int i = kv.indexOf(':'); if (i > 0) c.setRequestProperty(kv.substring(0, i).trim(), kv.substring(i + 1).trim()); }
        try {
            if (c.getResponseCode() != 200) throw new Exception("HTTP " + c.getResponseCode());
            try (InputStream in = c.getInputStream()) {
                ByteArrayOutputStream b = new ByteArrayOutputStream();
                byte[] buf = new byte[8192];
                for (int n; (n = in.read(buf)) > 0; ) b.write(buf, 0, n);
                return new JSONObject(b.toString("UTF-8"));
            }
        } finally { c.disconnect(); }
    }
}
