
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../palette.dart';
import '../state.dart';

/// Right-hand configuration panel: system prompt + sampling + tools.
class ConfigPanel extends StatelessWidget {
  const ConfigPanel({super.key});

  @override
  Widget build(BuildContext context) {
    return Container(
      width: 296,
      decoration: const BoxDecoration(
        color: Pal.bg,
        border: Border(left: BorderSide(color: Pal.surface2)),
      ),
      child: Consumer<AppState>(
        builder: (_, s, _) => ListView(
          padding: const EdgeInsets.fromLTRB(16, 14, 16, 20),
          children: [
            Row(
              children: [
                const Icon(Icons.edit_outlined, size: 15, color: Pal.gold),
                const SizedBox(width: 8),
                const Text(
                  'Configuration',
                  style: TextStyle(
                    fontSize: 15,
                    fontWeight: FontWeight.w600,
                    color: Pal.textStrong,
                  ),
                ),
                const Spacer(),
                _MiniButton(
                  label: 'Default',
                  onTap: () => s.update((st) {
                    st.temperature = 0.7;
                    st.topP = 0.8;
                    st.topK = 20;
                    st.maxSeqLen = 4096;
                    st.maxTokens = 123136;
                  }),
                ),
                const SizedBox(width: 6),
                _MiniButton(label: 'Save'),
                const SizedBox(width: 6),
                _MiniButton(label: 'Delete', enabled: false),
              ],
            ),
            const SizedBox(height: 16),
            const _Label('System Prompt'),
            const SizedBox(height: 7),
            TextField(
              minLines: 2,
              maxLines: 5,
              onChanged: (v) => s.update((st) => st.systemPrompt = v),
              style: const TextStyle(fontSize: 12.5, color: Pal.text, height: 1.5),
              decoration: InputDecoration(
                hintText: 'You are a helpful assistant…',
                hintStyle: const TextStyle(color: Pal.faint),
                filled: true,
                fillColor: Pal.surface,
                isDense: true,
                contentPadding: const EdgeInsets.all(10),
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(10),
                  borderSide: const BorderSide(color: Pal.surface2),
                ),
                enabledBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(10),
                  borderSide: const BorderSide(color: Pal.surface2),
                ),
              ),
            ),
            const _Section('Model', Icons.memory),
            _SectionBody(
              child: Padding(
                padding: const EdgeInsets.only(bottom: 12),
                child: Text(
                  s.selectedModel.isEmpty
                      ? 'No model selected — pick one from the composer chip'
                      : s.selectedModel,
                  style: const TextStyle(
                    fontSize: 11.5,
                    color: Pal.muted,
                    fontFamily: 'monospace',
                  ),
                ),
              ),
            ),
            _Section('Sampling', Icons.tune, initiallyOpen: true),
            _Param(
              label: 'Temperature',
              value: s.temperature.toStringAsFixed(1),
              min: 0,
              max: 2,
              v: s.temperature,
              onChanged: (v) => s.update((st) => st.temperature = v),
            ),
            _Param(
              label: 'Top P',
              value: s.topP.toStringAsFixed(1),
              min: 0,
              max: 1,
              v: s.topP,
              onChanged: (v) => s.update((st) => st.topP = v),
            ),
            _Param(
              label: 'Top K',
              value: '${s.topK}',
              min: 0,
              max: 100,
              v: s.topK.toDouble(),
              onChanged: (v) => s.update((st) => st.topK = v.round()),
            ),
            _Param(
              label: 'Max Seq Length',
              value: '${s.maxSeqLen}',
              min: 512,
              max: 32768,
              v: s.maxSeqLen.toDouble(),
              onChanged: (v) => s.update((st) => st.maxSeqLen = v.round()),
            ),
            _Param(
              label: 'Max Tokens',
              value: '${s.maxTokens}',
              min: 256,
              max: 131072,
              v: s.maxTokens.toDouble(),
              onChanged: (v) => s.update((st) => st.maxTokens = v.round()),
            ),
            _Section('Tools', Icons.build_outlined),
            const _ToolsBody(),
          ],
        ),
      ),
    );
  }
}

class _Label extends StatelessWidget {
  const _Label(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    return Text(
      text,
      style: const TextStyle(
        fontSize: 11.5,
        fontWeight: FontWeight.w600,
        color: Pal.muted,
      ),
    );
  }
}

class _MiniButton extends StatelessWidget {
  const _MiniButton({required this.label, this.onTap, this.enabled = true});

  final String label;
  final VoidCallback? onTap;
  final bool enabled;

  @override
  Widget build(BuildContext context) {
    return TextButton(
      onPressed: enabled ? onTap : null,
      style: TextButton.styleFrom(
        foregroundColor: enabled ? Pal.muted : Pal.faint,
        padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
        minimumSize: Size.zero,
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        textStyle: const TextStyle(fontSize: 11),
      ),
      child: Text(label),
    );
  }
}

/// Collapsible config section (Model / Sampling / Tools).
class _Section extends StatefulWidget {
  const _Section(this.title, this.icon, {this.initiallyOpen = false});

  final String title;
  final IconData icon;
  final bool initiallyOpen;

  @override
  State<_Section> createState() => _SectionState();
}

class _SectionState extends State<_Section> {
  late bool _open = widget.initiallyOpen;

  @override
  Widget build(BuildContext context) {
    return InkWell(
      onTap: () => setState(() => _open = !_open),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: 13),
        child: Row(
          children: [
            Icon(widget.icon, size: 14, color: Pal.gold),
            const SizedBox(width: 8),
            Expanded(
              child: Text(
                widget.title,
                style: const TextStyle(
                  fontSize: 13,
                  fontWeight: FontWeight.w600,
                  color: Pal.textStrong,
                ),
              ),
            ),
            Icon(
              _open ? Icons.expand_less : Icons.expand_more,
              size: 16,
              color: Pal.faint,
            ),
          ],
        ),
      ),
    );
  }
}

class _SectionBody extends StatelessWidget {
  const _SectionBody({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) => child;
}

class _Param extends StatelessWidget {
  const _Param({
    required this.label,
    required this.value,
    required this.min,
    required this.max,
    required this.v,
    required this.onChanged,
  });

  final String label;
  final String value;
  final double min;
  final double max;
  final double v;
  final ValueChanged<double> onChanged;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 14),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            children: [
              Text(label, style: const TextStyle(fontSize: 12, color: Pal.text)),
              const Spacer(),
              Text(
                value,
                style: const TextStyle(
                  fontSize: 11.5,
                  color: Pal.muted,
                  fontFamily: 'monospace',
                ),
              ),
            ],
          ),
          Slider(
            min: min,
            max: max,
            value: v.clamp(min, max),
            onChanged: onChanged,
          ),
        ],
      ),
    );
  }
}

/// Tools section content (cosmetic in v1 — mirrors the studio panel).
class _ToolsBody extends StatefulWidget {
  const _ToolsBody();

  @override
  State<_ToolsBody> createState() => _ToolsBodyState();
}

class _ToolsBodyState extends State<_ToolsBody> {
  bool _autoHeal = true;
  double _maxCalls = 25;

  @override
  Widget build(BuildContext context) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Row(
          children: [
            const Expanded(
              child: Text(
                'Auto Heal Tool Calls',
                style: TextStyle(fontSize: 12, color: Pal.text),
              ),
            ),
            Switch(
              value: _autoHeal,
              onChanged: (v) => setState(() => _autoHeal = v),
            ),
          ],
        ),
        const SizedBox(height: 4),
        _Param(
          label: 'Max Tool Calls Per Message',
          value: '${_maxCalls.round()}',
          min: 0,
          max: 50,
          v: _maxCalls,
          onChanged: (v) => setState(() => _maxCalls = v),
        ),
      ],
    );
  }
}
