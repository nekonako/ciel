
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../palette.dart';
import '../state.dart';
import '../widgets/composer.dart';

/// Chat transcript + composer.
class ChatView extends StatelessWidget {
  const ChatView({super.key, required this.conv});

  final Conversation conv;

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Expanded(
          child: Consumer<AppState>(
            builder: (_, s, _) {
              final streaming = s.streaming;
              return ListView.builder(
                padding: const EdgeInsets.only(top: 26, bottom: 8),
                itemCount: conv.messages.length,
                itemBuilder: (_, i) {
                  final m = conv.messages[i];
                  final isLast = i == conv.messages.length - 1;
                  return _MessageRow(
                    message: m,
                    caret: streaming && isLast && m.role == 'assistant',
                  );
                },
              );
            },
          ),
        ),
        Consumer<AppState>(
          builder: (_, s, _) => Column(
            children: [
              if (s.error != null)
                Padding(
                  padding: const EdgeInsets.fromLTRB(20, 0, 20, 8),
                  child: Align(
                    alignment: Alignment.centerLeft,
                    child: Text(
                      '⚠ ${s.error}',
                      style: const TextStyle(
                        fontSize: 11.5,
                        color: Pal.rose,
                        fontFamily: 'monospace',
                      ),
                    ),
                  ),
                ),
              Padding(
                padding: const EdgeInsets.fromLTRB(20, 4, 20, 16),
                child: Center(
                  child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 680),
                    child: const Composer(autofocus: false),
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _MessageRow extends StatelessWidget {
  const _MessageRow({required this.message, required this.caret});

  final ChatMessage message;
  final bool caret;

  @override
  Widget build(BuildContext context) {
    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 680),
        child: Padding(
          padding: const EdgeInsets.fromLTRB(20, 0, 20, 22),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                message.role.toUpperCase(),
                style: const TextStyle(
                  fontSize: 10.5,
                  letterSpacing: 1.2,
                  fontWeight: FontWeight.w600,
                  color: Pal.faint,
                ),
              ),
              const SizedBox(height: 6),
              SelectableText(
                caret ? '${message.content}▌' : message.content,
                style: const TextStyle(
                  fontSize: 14,
                  color: Pal.text,
                  height: 1.65,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
