
import 'package:flutter/foundation.dart';

import 'api.dart';

class ChatMessage {
  ChatMessage(this.role, this.content);

  final String role;
  String content;
}

class Conversation {
  final List<ChatMessage> messages = [];

  String get title {
    if (messages.isEmpty) return 'New chat';
    final flat = messages.first.content.replaceAll('\n', ' ').trim();
    return flat.length > 42 ? '${flat.substring(0, 42)}…' : flat;
  }
}

/// App-level state: conversations, settings, model selection, streaming.
class AppState extends ChangeNotifier {
  AppState(this.api);

  final CielApi api;

  final List<Conversation> conversations = [];
  Conversation? active;
  bool streaming = false;
  String? error;

  // ---- generation settings (bound to the configuration panel) ----
  String systemPrompt = '';
  double temperature = 0.7;
  double topP = 0.8;
  int topK = 20;
  int maxSeqLen = 4096;
  int maxTokens = 123136;

  List<String> models = [];
  String selectedModel = '';

  void update(void Function(AppState) fn) {
    fn(this);
    notifyListeners();
  }

  Future<void> loadModels() async {
    try {
      models = await api.listModels();
      if (models.isNotEmpty && selectedModel.isEmpty) {
        selectedModel = models.first;
      }
    } catch (_) {
      // Server offline — keep whatever we have; UI shows the hint.
    }
    notifyListeners();
  }

  void newChat() {
    active = null;
    error = null;
    notifyListeners();
  }

  void open(Conversation conversation) {
    active = conversation;
    error = null;
    notifyListeners();
  }

  Future<void> send(String text) async {
    final trimmed = text.trim();
    if (trimmed.isEmpty || streaming) return;
    final conv = active ??= Conversation();
    if (!conversations.contains(conv)) conversations.insert(0, conv);
    conv.messages.add(ChatMessage('user', trimmed));
    final reply = ChatMessage('assistant', '');
    conv.messages.add(reply);
    active = conv;
    streaming = true;
    error = null;
    notifyListeners();
    try {
      final msgs = <Map<String, String>>[];
      if (systemPrompt.trim().isNotEmpty) {
        msgs.add({'role': 'system', 'content': systemPrompt.trim()});
      }
      for (final m in conv.messages) {
        if (m == reply) break;
        msgs.add({'role': m.role, 'content': m.content});
      }
      await api.streamChat(
        model: selectedModel.isEmpty ? 'ciel' : selectedModel,
        messages: msgs,
        temperature: temperature,
        topP: topP,
        presencePenalty: 0.0,
        maxTokens: maxTokens,
        onDelta: (delta) {
          reply.content += delta;
          notifyListeners();
        },
      );
    } catch (e) {
      error = e.toString();
      if (reply.content.isEmpty) conv.messages.remove(reply);
    } finally {
      streaming = false;
      notifyListeners();
    }
  }
}
