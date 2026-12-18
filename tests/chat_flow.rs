use androidapp::inference::{InferenceEngine, MockInferenceEngine, UnavailableInferenceEngine};
use androidapp::views::{build_conversation_messages, SYSTEM_PROMPT};

/// Mirrors the submit handler in `ChatSession`: append the question, generate
/// a reply through the engine seam, and store the answer (or the error).
fn submit_question(
    engine: &dyn InferenceEngine,
    questions: &mut Vec<String>,
    answers: &mut Vec<String>,
    question: &str,
) -> Result<String, String> {
    let messages = build_conversation_messages(questions, answers, question);
    let reply = engine.generate(&messages)?;
    questions.push(question.to_string());
    answers.push(reply.clone());
    Ok(reply)
}

#[test]
fn conversation_history_includes_system_and_answered_turns_only() {
    let questions = vec!["first".to_string(), "unanswered".to_string()];
    let answers = vec!["first answer".to_string(), String::new()];

    let messages = build_conversation_messages(&questions, &answers, "current");

    assert_eq!(messages.len(), 4);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[0].content, SYSTEM_PROMPT);
    assert_eq!(messages[1].content, "first");
    assert_eq!(messages[2].role, "assistant");
    assert_eq!(messages[3].content, "current");
}

#[test]
fn app_can_talk_to_a_mock_llm_end_to_end() {
    let engine = MockInferenceEngine::new("Paris is the capital of France.");
    let mut questions = Vec::new();
    let mut answers = Vec::new();

    let reply = submit_question(&engine, &mut questions, &mut answers, "Capital of France?")
        .expect("mock reply");
    assert_eq!(reply, "Paris is the capital of France.");
    assert_eq!(questions, vec!["Capital of France?".to_string()]);
    assert_eq!(answers, vec!["Paris is the capital of France.".to_string()]);

    let calls = engine.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].last().expect("last message").content, "Capital of France?");

    // A second turn carries the first exchange into the prompt.
    submit_question(&engine, &mut questions, &mut answers, "And of Japan?")
        .expect("second mock reply");
    let calls = engine.calls();
    assert_eq!(calls[1].len(), 4);
    assert_eq!(calls[1][2].content, "Paris is the capital of France.");
}

#[test]
fn app_surfaces_engine_failure_without_losing_the_question() {
    let engine = UnavailableInferenceEngine;
    let mut questions = Vec::new();
    let mut answers = Vec::new();

    let result = submit_question(&engine, &mut questions, &mut answers, "Anyone there?");
    assert!(result.is_err());
    assert!(questions.is_empty());
    assert!(answers.is_empty());
}
