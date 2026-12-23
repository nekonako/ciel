// Emotion vocabulary shared by every renderer, mapped onto the LivLiv
// player's standard expression ids (FORMAT.md appendix A). Empty string =
// neutral. Only ids the loaded model actually has are applied —
// setExpression returns false otherwise — the plexus tint uses the raw
// emotion name either way.
export const EMOTION_TO_EXPRESSION: Record<string, string> = {
  neutral: "",
  joy: "smile",
  sad: "sad",
  angry: "angry",
  surprised: "surprised",
  smug: "smug",
  shy: "shy",
};
