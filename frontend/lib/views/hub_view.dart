
import 'package:flutter/material.dart';

import '../palette.dart';
import '../widgets/composer.dart';

const _suggestions = [
  'How do KV caches work and why do they matter for long contexts?',
  'Create a live weather dashboard in HTML using no API key. Show me the code',
  'Solve the integral of x·sin(x), and verify it',
  'Draw an SVG of a cute cloud & show the code',
];

/// Empty / new-chat view: greeting, suggestion cards, composer.
class HubView extends StatefulWidget {
  const HubView({super.key});

  @override
  State<HubView> createState() => _HubViewState();
}

class _HubViewState extends State<HubView> {
  final _ctrl = TextEditingController();

  @override
  void dispose() {
    _ctrl.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return SingleChildScrollView(
      child: Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 720),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(20, 60, 20, 24),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    const Icon(Icons.auto_awesome, size: 22, color: Pal.gold),
                    const SizedBox(width: 12),
                    Flexible(
                      child: Text(
                        "What's on your mind today?",
                        textAlign: TextAlign.center,
                        style: TextStyle(
                          fontSize: 26,
                          fontWeight: FontWeight.w600,
                          color: Pal.textStrong,
                          letterSpacing: 0.2,
                        ),
                      ),
                    ),
                  ],
                ),
                const SizedBox(height: 34),
                _SuggestionGrid(onTap: (s) => setState(() => _ctrl.text = s)),
                const SizedBox(height: 14),
                Composer(controller: _ctrl),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _SuggestionGrid extends StatelessWidget {
  const _SuggestionGrid({required this.onTap});

  final ValueChanged<String> onTap;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (_, c) {
        final w = (c.maxWidth - 12) / 2;
        Widget card(String text) => SizedBox(
              width: w,
              child: _SuggestionCard(text: text, onTap: () => onTap(text)),
            );
        return Column(
          children: [
            Row(
              children: [
                card(_suggestions[0]),
                const SizedBox(width: 12),
                card(_suggestions[1]),
              ],
            ),
            const SizedBox(height: 12),
            Row(
              children: [
                card(_suggestions[2]),
                const SizedBox(width: 12),
                card(_suggestions[3]),
              ],
            ),
          ],
        );
      },
    );
  }
}

class _SuggestionCard extends StatelessWidget {
  const _SuggestionCard({required this.text, required this.onTap});

  final String text;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: Pal.surface,
      borderRadius: BorderRadius.circular(14),
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(14),
        child: Container(
          height: 96,
          padding: const EdgeInsets.all(14),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(14),
            border: Border.all(color: Pal.surface2),
          ),
          child: Text(
            text,
            maxLines: 3,
            overflow: TextOverflow.ellipsis,
            style: const TextStyle(
              fontSize: 12.5,
              color: Pal.text,
              height: 1.5,
            ),
          ),
        ),
      ),
    );
  }
}
