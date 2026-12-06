package dev.tradingroom.m0;

import com.google.androidgamesdk.GameActivity;

// Thin Java layer; push, widget and biometric code will hang off this class later. All UI is Rust (libmain.so).
public class MainActivity extends GameActivity {
    static {
        System.loadLibrary("main");
    }
}
