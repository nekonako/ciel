
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import 'api.dart';
import 'palette.dart';
import 'state.dart';
import 'views/shell.dart';

void main() {
  runApp(const CielApp());
}

class CielApp extends StatelessWidget {
  const CielApp({super.key, this.initial});

  /// Injected in tests to avoid touching the network.
  final AppState? initial;

  @override
  Widget build(BuildContext context) {
    return ChangeNotifierProvider<AppState>(
      create: (_) =>
          initial ?? (AppState(CielApi('http://127.0.0.1:8080'))..loadModels()),
      child: MaterialApp(
        title: 'ciel',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(
          useMaterial3: true,
          brightness: Brightness.dark,
          scaffoldBackgroundColor: Pal.bg,
          colorScheme: const ColorScheme.dark(
            primary: Pal.gold,
            surface: Pal.surface,
            onSurface: Pal.text,
          ),
          textSelectionTheme: const TextSelectionThemeData(
            cursorColor: Pal.gold,
            selectionColor: Color(0x59C5A477),
          ),
          sliderTheme: const SliderThemeData(
            trackHeight: 4,
            activeTrackColor: Pal.gold,
            inactiveTrackColor: Pal.surface2,
            thumbColor: Pal.gold,
            overlayColor: Color(0x33C5A477),
            overlayShape: RoundSliderOverlayShape(overlayRadius: 12),
          ),
          snackBarTheme: const SnackBarThemeData(
            backgroundColor: Pal.surface2,
            contentTextStyle: TextStyle(color: Pal.text),
            behavior: SnackBarBehavior.floating,
          ),
          dialogTheme: const DialogThemeData(
            backgroundColor: Pal.surface,
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.all(Radius.circular(14)),
            ),
          ),
        ),
        home: const Shell(),
      ),
    );
  }
}
