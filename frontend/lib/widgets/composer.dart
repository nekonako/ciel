
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../palette.dart';
import '../state.dart';

/// The "Ask anything" composer card: input, tool chips, model chip, send.
class Composer extends StatefulWidget {
  const Composer({super.key, this.controller, this.autofocus = true});

  final TextEditingController? controller;
  final bool autofocus;

  @override
  State<Composer> createState() => _ComposerState();
}

class _ComposerState extends State<Composer> {
  late final TextEditingController _ctrl =
      widget.controller ?? TextEditingController();
  bool _think = true;

  @override
  void dispose() {
    if (widget.controller == null) _ctrl.dispose();
    super.dispose();
  }

  void _send() {
    final text = _ctrl.text;
    if (text.trim().isEmpty) return;
    _ctrl.clear();
    context.read<AppState>().send(text);
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      decoration: BoxDecoration(
        color: Pal.surface,
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Pal.surface2),
      ),
      padding: const EdgeInsets.fromLTRB(14, 12, 10, 8),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          TextField(
            controller: _ctrl,
            autofocus: widget.autofocus,
            maxLines: 5,
            minLines: 1,
            style: const TextStyle(color: Pal.text, fontSize: 14.5, height: 1.5),
            decoration: const InputDecoration(
              hintText: 'Ask anything',
              hintStyle: TextStyle(color: Pal.faint),
              border: InputBorder.none,
              isDense: true,
              contentPadding: EdgeInsets.zero,
            ),
            onSubmitted: (_) => _send(),
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              // Tool chips scroll horizontally on narrow viewports; the
              // model chip, mic and send button stay pinned to the right.
              Expanded(
                child: SingleChildScrollView(
                  scrollDirection: Axis.horizontal,
                  child: Row(
                    children: [
                      _chip(context, icon: Icons.attach_file, label: ''),
                      _chip(
                        context,
                        icon: Icons.lightbulb_outline,
                        label: 'Think',
                        active: _think,
                        onTap: () => setState(() => _think = !_think),
                      ),
                      _chip(context, icon: Icons.public, label: 'Search'),
                      _chip(context, icon: Icons.terminal, label: 'Code'),
                    ],
                  ),
                ),
              ),
              const _ModelChip(),
              IconButton(
                tooltip: 'Voice input (ciel-voice)',
                onPressed: () => _snack(context, 'Voice input requires the ciel-voice daemon'),
                icon: const Icon(Icons.mic_none, size: 18, color: Pal.muted),
              ),
              const SizedBox(width: 2),
              InkWell(
                onTap: _send,
                customBorder: const CircleBorder(),
                child: Container(
                  width: 34,
                  height: 34,
                  decoration: const BoxDecoration(color: Pal.gold, shape: BoxShape.circle),
                  child: const Icon(Icons.arrow_upward, size: 18, color: Pal.bg),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _chip(
    BuildContext context, {
    required IconData icon,
    required String label,
    bool active = false,
    VoidCallback? onTap,
  }) {
    return InkWell(
      onTap: onTap ?? () {},
      borderRadius: BorderRadius.circular(8),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 9, vertical: 6),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(icon, size: 14, color: active ? Pal.gold : Pal.muted),
            if (label.isNotEmpty) ...[
              const SizedBox(width: 6),
              Text(
                label,
                style: TextStyle(fontSize: 12, color: active ? Pal.gold : Pal.muted),
              ),
            ],
          ],
        ),
      ),
    );
  }

  static void _snack(BuildContext context, String msg) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(msg), duration: const Duration(seconds: 2)),
    );
  }
}

/// Pill that shows the active model and opens the picker dialog.
class _ModelChip extends StatelessWidget {
  const _ModelChip();

  @override
  Widget build(BuildContext context) {
    final label = context.select<AppState, String>((s) => s.selectedModel);
    return InkWell(
      onTap: () => showDialog<void>(
        context: context,
        builder: (_) => const ModelPickerDialog(),
      ),
      borderRadius: BorderRadius.circular(99),
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 11, vertical: 5),
        decoration: BoxDecoration(
          color: Pal.surface2,
          borderRadius: BorderRadius.circular(99),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.auto_awesome, size: 12, color: Pal.gold),
            const SizedBox(width: 7),
            ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 220),
              child: Text(
                label.isEmpty ? 'select model' : label,
                overflow: TextOverflow.ellipsis,
                style: const TextStyle(fontSize: 12, color: Pal.text),
              ),
            ),
            const Icon(Icons.expand_more, size: 14, color: Pal.faint),
          ],
        ),
      ),
    );
  }
}

/// Model picker: lists models reported by ciel-server (/v1/models).
class ModelPickerDialog extends StatefulWidget {
  const ModelPickerDialog({super.key});

  @override
  State<ModelPickerDialog> createState() => _ModelPickerDialogState();
}

class _ModelPickerDialogState extends State<ModelPickerDialog> {
  @override
  void initState() {
    super.initState();
    context.read<AppState>().loadModels();
  }

  @override
  Widget build(BuildContext context) {
    final s = context.watch<AppState>();
    return Dialog(
      child: SizedBox(
        width: 480,
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Row(
                children: [
                  const Text(
                    'Select model',
                    style: TextStyle(
                      fontSize: 15,
                      fontWeight: FontWeight.w600,
                      color: Pal.textStrong,
                    ),
                  ),
                  const Spacer(),
                  IconButton(
                    tooltip: 'Refresh',
                    onPressed: s.loadModels,
                    icon: const Icon(Icons.refresh, size: 17, color: Pal.muted),
                  ),
                ],
              ),
              const SizedBox(height: 6),
              Flexible(
                child: s.models.isEmpty
                    ? const Padding(
                        padding: EdgeInsets.symmetric(vertical: 18),
                        child: Text(
                          'ciel-server is offline — no models reported.\n'
                          'Start it with: cargo run -p ciel-server',
                          style: TextStyle(color: Pal.faint, height: 1.6),
                        ),
                      )
                    : ListView.builder(
                        shrinkWrap: true,
                        itemCount: s.models.length,
                        itemBuilder: (_, i) {
                          final model = s.models[i];
                          final selected = model == s.selectedModel;
                          return ListTile(
                            dense: true,
                            leading: Icon(
                              selected
                                  ? Icons.radio_button_checked
                                  : Icons.radio_button_unchecked,
                              size: 17,
                              color: selected ? Pal.gold : Pal.faint,
                            ),
                            title: Text(
                              model,
                              style: TextStyle(
                                fontSize: 12.5,
                                color: selected ? Pal.textStrong : Pal.text,
                                fontFamily: 'monospace',
                              ),
                            ),
                            onTap: () {
                              context.read<AppState>().update((st) => st.selectedModel = model);
                              Navigator.of(context).pop();
                            },
                          );
                        },
                      ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
