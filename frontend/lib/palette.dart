/// ciel palette — user-specified warm-neutral base ramp (base00-base0F).
/// Flat colors, gentle contrast. Roles: base00 bg · base01 surface ·
/// base02 hover/active · base05 text · base07 strong · base04 muted ·
/// base03 faint (meta only) · base0A gold primary · base0B olive success ·
/// base08 rose danger.
library;

import 'package:flutter/material.dart';

abstract final class Pal {
  static const bg = Color(0xFF1B1B1C); // base00
  static const surface = Color(0xFF252527); // base01
  static const surface2 = Color(0xFF343336); // base02
  static const faint = Color(0xFF776B65); // base03
  static const muted = Color(0xFFAA9B90); // base04
  static const text = Color(0xFFD0C3B7); // base05
  static const textStrong = Color(0xFFE9DCCB); // base07
  static const rose = Color(0xFFB88991); // base08 (danger)
  static const terracotta = Color(0xFFD19A80); // base09
  static const gold = Color(0xFFC5A477); // base0A (primary)
  static const olive = Color(0xFF929B7C); // base0B (success)
  static const sage = Color(0xFFA2AAA0); // base0C
  static const dustBlue = Color(0xFF8995A5); // base0D
  static const lavender = Color(0xFF9A8798); // base0E
  static const copper = Color(0xFFC58B72); // base0F
}
