
import 'dart:convert';

import 'package:http/http.dart' as http;

/// Minimal OpenAI-compatible client for ciel-server.
class CielApi {
  CielApi(this.baseUrl);

  final String baseUrl;

  /// GET /v1/models — available model ids.
  Future<List<String>> listModels() async {
    final res = await http
        .get(Uri.parse('$baseUrl/v1/models'))
        .timeout(const Duration(seconds: 4));
    if (res.statusCode != 200) throw Exception('HTTP ${res.statusCode}');
    final data =
        (jsonDecode(utf8.decode(res.bodyBytes)) as Map<String, dynamic>)['data']
            as List<dynamic>;
    return data.map((m) => (m as Map<String, dynamic>)['id'] as String).toList();
  }

  /// POST /v1/chat/completions with SSE streaming. [onDelta] fires per chunk.
  Future<void> streamChat({
    required String model,
    required List<Map<String, String>> messages,
    required double temperature,
    required double topP,
    required double presencePenalty,
    required int maxTokens,
    required void Function(String delta) onDelta,
  }) async {
    final client = http.Client();
    final req = http.Request('POST', Uri.parse('$baseUrl/v1/chat/completions'))
      ..headers['content-type'] = 'application/json'
      ..body = jsonEncode({
        'model': model,
        'messages': messages,
        'stream': true,
        'temperature': temperature,
        'top_p': topP,
        'presence_penalty': presencePenalty,
        'max_tokens': maxTokens,
      });
    final res = await client.send(req);
    if (res.statusCode != 200) {
      final body = await res.stream.bytesToString();
      client.close();
      throw Exception('HTTP ${res.statusCode}: ${body.trim()}');
    }
    for (final raw in res.stream.toString().split('\n')) {
      final line = raw.trim();
      if (!line.startsWith('data:')) continue;
      final payload = line.substring(5).trim();
      if (payload == '[DONE]') break;
      try {
        final delta =
            (jsonDecode(payload) as Map<String, dynamic>)['choices']
                ?.firstOrNull?['delta']?['content'];
        if (delta is String && delta.isNotEmpty) onDelta(delta);
      } on FormatException {
        // Partial JSON line split across SSE chunks — skip, next line wins.
        continue;
      }
    }
    client.close();
  }
}

extension _FirstOrNull<T> on List<T> {
  T? get firstOrNull => isEmpty ? null : first;
}
