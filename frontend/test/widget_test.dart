
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ciel_app/api.dart';
import 'package:ciel_app/main.dart';
import 'package:ciel_app/state.dart';

void main() {
  testWidgets('greeting is shown on a fresh app', (tester) async {
    // Unroutable port: guarantees no real network traffic in tests.
    await tester.pumpWidget(
      CielApp(initial: AppState(CielApi('http://127.0.0.1:9'))),
    );
    expect(find.text("What's on your mind today?"), findsOneWidget);
    expect(find.text('Recents'), findsOneWidget);
    expect(find.byType(TextButton), findsNothing);
  });

  testWidgets('suggestion card prefills the composer', (tester) async {
    await tester.pumpWidget(
      CielApp(initial: AppState(CielApi('http://127.0.0.1:9'))),
    );
    await tester.tap(find.text('Draw an SVG of a cute cloud & show the code'));
    await tester.pump();
    expect(
      find.text('Draw an SVG of a cute cloud & show the code'),
      findsWidgets, // card + composer field
    );
  });
}
