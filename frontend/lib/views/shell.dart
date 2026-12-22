
import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../palette.dart';
import '../state.dart';
import '../widgets/composer.dart';
import 'chat_view.dart';
import 'config_panel.dart';
import 'hub_view.dart';

/// App shell: sidebar + top bar + content + optional configuration panel.
class Shell extends StatefulWidget {
  const Shell({super.key});

  @override
  State<Shell> createState() => _ShellState();
}

class _ShellState extends State<Shell> {
  bool _sidebar = true;
  bool _config = false;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Row(
        children: [
          if (_sidebar) _Sidebar(
            onToggleConfig: () => setState(() => _config = !_config),
          ),
          Expanded(
            child: Column(
              children: [
                _TopBar(
                  sidebarHidden: !_sidebar,
                  onToggleSidebar: () => setState(() => _sidebar = !_sidebar),
                  configOpen: _config,
                  onToggleConfig: () => setState(() => _config = !_config),
                ),
                Expanded(
                  child: Consumer<AppState>(
                    builder: (_, s, _) {
                      final conv = s.active;
                      final showChat = conv != null && conv.messages.isNotEmpty;
                      return showChat ? ChatView(conv: conv) : const HubView();
                    },
                  ),
                ),
              ],
            ),
          ),
          if (_config) const ConfigPanel(),
        ],
      ),
    );
  }
}

class _TopBar extends StatelessWidget {
  const _TopBar({
    required this.sidebarHidden,
    required this.onToggleSidebar,
    required this.configOpen,
    required this.onToggleConfig,
  });

  final bool sidebarHidden;
  final VoidCallback onToggleSidebar;
  final bool configOpen;
  final VoidCallback onToggleConfig;

  @override
  Widget build(BuildContext context) {
    return Container(
      height: 46,
      padding: const EdgeInsets.symmetric(horizontal: 10),
      decoration: const BoxDecoration(
        color: Pal.bg,
        border: Border(bottom: BorderSide(color: Pal.surface)),
      ),
      child: Row(
        children: [
          IconButton(
            tooltip: 'Toggle sidebar',
            onPressed: onToggleSidebar,
            icon: const Icon(Icons.menu, size: 17, color: Pal.muted),
          ),
          const Spacer(),
          const _TokenMeter(),
          IconButton(
            tooltip: 'Configuration',
            onPressed: onToggleConfig,
            icon: Icon(
              Icons.tune,
              size: 17,
              color: configOpen ? Pal.gold : Pal.muted,
            ),
          ),
        ],
      ),
    );
  }
}

/// Approximate context usage against a 409.6k window (chars / 4 heuristic).
class _TokenMeter extends StatelessWidget {
  const _TokenMeter();

  @override
  Widget build(BuildContext context) {
    final conv = context.select<AppState, Conversation?>((s) => s.active);
    final chars = conv?.messages.fold<int>(0, (n, m) => n + m.content.length) ?? 0;
    final tokens = (chars / 4).ceil();
    final frac = (tokens / 409600).clamp(0.0, 1.0);
    return Padding(
      padding: const EdgeInsets.only(right: 6),
      child: Row(
        children: [
          SizedBox(
            width: 13,
            height: 13,
            child: CircularProgressIndicator(
              value: frac,
              strokeWidth: 2,
              color: Pal.gold,
              backgroundColor: Pal.surface2,
            ),
          ),
          const SizedBox(width: 7),
          Text(
            '${(tokens / 1000).toStringAsFixed(1)}k / 409.6k',
            style: const TextStyle(
              fontSize: 11.5,
              color: Pal.muted,
              fontFamily: 'monospace',
            ),
          ),
        ],
      ),
    );
  }
}

class _Sidebar extends StatelessWidget {
  const _Sidebar({required this.onToggleConfig});

  final VoidCallback onToggleConfig;

  @override
  Widget build(BuildContext context) {
    final activeId = context.select<AppState, Conversation?>((s) => s.active);
    return Container(
      width: 250,
      decoration: const BoxDecoration(
        color: Pal.surface,
        border: Border(right: BorderSide(color: Pal.surface2)),
      ),
      child: Column(
        children: [
          _SidebarHeader(),
          _NavItem(
            icon: Icons.edit_outlined,
            label: 'New chat',
            active: activeId == null,
            onTap: () => context.read<AppState>().newChat(),
          ),
          _NavItem(
            icon: Icons.grid_view_outlined,
            label: 'Model hub',
            onTap: () => showDialog<void>(
              context: context,
              builder: (_) => const ModelPickerDialog(),
            ),
          ),
          _NavItem(
            icon: Icons.collections_bookmark_outlined,
            label: 'Library',
            onTap: () => _snack(context, 'Library — coming soon'),
          ),
          _NavItem(
            icon: Icons.mic_none,
            label: 'Voice',
            onTap: () => _snack(context, 'Voice requires the ciel-voice daemon'),
          ),
          const Padding(
            padding: EdgeInsets.fromLTRB(16, 18, 16, 6),
            child: Align(
              alignment: Alignment.centerLeft,
              child: Text(
                'Recents',
                style: TextStyle(
                  fontSize: 11,
                  fontWeight: FontWeight.w600,
                  color: Pal.faint,
                ),
              ),
            ),
          ),
          Expanded(
            child: Consumer<AppState>(
              builder: (_, s, _) => ListView.builder(
                padding: const EdgeInsets.symmetric(horizontal: 8),
                itemCount: s.conversations.length,
                itemBuilder: (_, i) {
                  final conv = s.conversations[i];
                  return _RecentTile(conv: conv, active: conv == s.active);
                },
              ),
            ),
          ),
          _SidebarFooter(onToggleConfig: onToggleConfig),
        ],
      ),
    );
  }

  static void _snack(BuildContext context, String msg) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(msg), duration: const Duration(seconds: 2)),
    );
  }
}

class _SidebarHeader extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return const Padding(
      padding: EdgeInsets.fromLTRB(14, 14, 10, 12),
      child: Row(
        children: [
          _Logo(),
          SizedBox(width: 9),
          Flexible(
            child: Text(
              'ciel',
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontSize: 17,
                fontWeight: FontWeight.w700,
                color: Pal.textStrong,
                letterSpacing: 0.3,
              ),
            ),
          ),
          SizedBox(width: 7),
          _BetaChip(),
          Spacer(),
          Icon(Icons.search, size: 16, color: Pal.muted),
        ],
      ),
    );
  }
}

class _Logo extends StatelessWidget {
  const _Logo();

  @override
  Widget build(BuildContext context) {
    return Container(
      width: 30,
      height: 30,
      decoration: BoxDecoration(
        color: Pal.gold,
        borderRadius: BorderRadius.circular(9),
      ),
      child: const Icon(Icons.auto_awesome, size: 15, color: Pal.bg),
    );
  }
}

class _BetaChip extends StatelessWidget {
  const _BetaChip();

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
      decoration: BoxDecoration(
        border: Border.all(color: Pal.surface2),
        borderRadius: BorderRadius.circular(6),
      ),
      child: const Text(
        'BETA',
        style: TextStyle(
          fontSize: 8.5,
          fontWeight: FontWeight.w700,
          letterSpacing: 1,
          color: Pal.faint,
        ),
      ),
    );
  }
}

class _NavItem extends StatelessWidget {
  const _NavItem({
    required this.icon,
    required this.label,
    this.active = false,
    this.onTap,
  });

  final IconData icon;
  final String label;
  final bool active;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 1),
      child: Material(
        color: active ? Pal.surface2 : Colors.transparent,
        borderRadius: BorderRadius.circular(9),
        child: InkWell(
          onTap: onTap,
          borderRadius: BorderRadius.circular(9),
          hoverColor: const Color(0x14FFFFFF),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 9),
            child: Row(
              children: [
                Icon(icon, size: 16, color: active ? Pal.gold : Pal.muted),
                const SizedBox(width: 11),
                Text(
                  label,
                  style: TextStyle(
                    fontSize: 13,
                    color: active ? Pal.textStrong : Pal.text,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class _RecentTile extends StatelessWidget {
  const _RecentTile({required this.conv, required this.active});

  final Conversation conv;
  final bool active;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 1),
      child: Material(
        color: active ? Pal.surface2 : Colors.transparent,
        borderRadius: BorderRadius.circular(9),
        child: InkWell(
          onTap: () => context.read<AppState>().open(conv),
          borderRadius: BorderRadius.circular(9),
          hoverColor: const Color(0x14FFFFFF),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
            child: Text(
              conv.title,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(fontSize: 12.5, color: Pal.text),
            ),
          ),
        ),
      ),
    );
  }
}

class _SidebarFooter extends StatelessWidget {
  const _SidebarFooter({required this.onToggleConfig});

  final VoidCallback onToggleConfig;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.fromLTRB(14, 10, 8, 12),
      decoration: const BoxDecoration(
        border: Border(top: BorderSide(color: Pal.surface2)),
      ),
      child: Row(
        children: [
          Container(
            width: 28,
            height: 28,
            decoration: BoxDecoration(
              color: Pal.surface2,
              borderRadius: BorderRadius.circular(8),
            ),
            child: const Icon(Icons.person_outline, size: 15, color: Pal.muted),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'nekonako',
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(fontSize: 12.5, color: Pal.text),
                ),
                Text(
                  '127.0.0.1:8080',
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontSize: 10.5,
                    color: Pal.faint,
                    fontFamily: 'monospace',
                  ),
                ),
              ],
            ),
          ),
          const Spacer(),
          IconButton(
            tooltip: 'Configuration',
            onPressed: onToggleConfig,
            icon: const Icon(Icons.settings_outlined, size: 16, color: Pal.muted),
          ),
        ],
      ),
    );
  }
}
