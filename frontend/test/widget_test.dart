
import 'package:flutter_test/flutter_test.dart';

import 'package:ciel_app/api.dart';
import 'package:ciel_app/main.dart';
import 'package:ciel_app/state.dart';

void main() {
  testWidgets('empty state shows the composer without placeholder content',
      (tester) async {
    // Unroutable port: guarantees no real network traffic in tests.
    await tester.pumpWidget(
      CielApp(initial: AppState(CielApi('http://127.0.0.1:9'))),
    );
    // The empty state is just the composer: no greeting, no suggestion
    // cards and no placeholder tool chips.
    expect(find.text("What's on your mind today?"), findsNothing);
    expect(find.text('Think'), findsNothing);
    expect(find.text('Search'), findsNothing);
    expect(find.text('Ask anything'), findsOneWidget);
    expect(find.text('Recents'), findsOneWidget);
  });
}
