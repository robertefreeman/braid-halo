//! Chat template rendering and `<think>` / `<tool_call>` output parsing for Dory 2.0 4B.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ParsedFunctionCall,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParsedFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub struct TemplateOptions {
    pub enable_thinking: bool,
    pub medium_effort: bool,
    pub truncate_history_thinking: bool,
}

impl Default for TemplateOptions {
    fn default() -> Self {
        Self {
            enable_thinking: true,
            medium_effort: false,
            truncate_history_thinking: true,
        }
    }
}

fn content_to_string(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

fn render_tools_section(tools: &[Value]) -> String {
    let mut out = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for tool in tools {
        let f = tool.get("function").unwrap_or(tool);
        let name = f.get("name").and_then(|x| x.as_str()).unwrap_or("");
        out.push_str("\n<function>\n<name>");
        out.push_str(name);
        out.push_str("</name>");
        if let Some(desc) = f.get("description").and_then(|x| x.as_str()) {
            out.push_str("\n<description>");
            out.push_str(desc.trim());
            out.push_str("</description>");
        }
        out.push_str("\n<parameters>");
        if let Some(params) = f.get("parameters").and_then(|x| x.as_object()) {
            if let Some(props) = params.get("properties").and_then(|x| x.as_object()) {
                for (pname, pfields) in props {
                    out.push_str("\n<parameter>\n<name>");
                    out.push_str(pname);
                    out.push_str("</name>");
                    if let Some(ty) = pfields.get("type").and_then(|x| x.as_str()) {
                        out.push_str("\n<type>");
                        out.push_str(ty);
                        out.push_str("</type>");
                    }
                    if let Some(desc) = pfields.get("description").and_then(|x| x.as_str()) {
                        out.push_str("\n<description>");
                        out.push_str(desc.trim());
                        out.push_str("</description>");
                    }
                    if let Some(en) = pfields.get("enum") {
                        out.push_str("\n<enum>");
                        out.push_str(&en.to_string());
                        out.push_str("</enum>");
                    }
                    out.push_str("\n</parameter>");
                }
            }
            if let Some(req) = params.get("required") {
                out.push_str("\n<required>");
                out.push_str(&req.to_string());
                out.push_str("</required>");
            }
        }
        out.push_str("\n</parameters>\n</function>");
    }
    out.push_str(
        "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
         <tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
         <parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
         </function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
         - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
         - Required parameters MUST be specified\n\
         - You may provide optional reasoning for your function call in natural language BEFORE the function call, \
         but NOT after the function call.\n</IMPORTANT>",
    );
    out
}

/// Render OpenAI-style chat messages using Dory 2.0's ChatML + `<think>` + `<tool_call>` template.
pub fn render_chat_prompt(
    messages: &[ChatMessage],
    tools: &[Value],
    opts: &TemplateOptions,
) -> String {
    let mut out = String::new();
    let (system_msg, loop_msgs) = if messages.first().map(|m| m.role.as_str()) == Some("system") {
        (Some(content_to_string(messages[0].content.as_ref())), &messages[1..])
    } else {
        (None, messages)
    };

    let last_user_idx = loop_msgs
        .iter()
        .rposition(|m| m.role == "user")
        .map(|i| i as isize)
        .unwrap_or(-1);

    if system_msg.is_some() || !tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        if let Some(ref sys) = system_msg {
            out.push_str(sys);
        }
        if !tools.is_empty() {
            if system_msg.as_ref().is_some_and(|s| !s.is_empty()) {
                out.push_str("\n\n");
            }
            out.push_str(&render_tools_section(tools));
        }
        out.push_str("<|im_end|>\n");
    }

    for (idx, m) in loop_msgs.iter().enumerate() {
        match m.role.as_str() {
            "assistant" => {
                let raw_content = content_to_string(m.content.as_ref());
                let content = if let Some(ref rc) = m.reasoning_content {
                    if !rc.trim().is_empty() {
                        format!("<think>\n{rc}</think>{raw_content}")
                    } else {
                        raw_content
                    }
                } else if !raw_content.contains("<think>") && !raw_content.contains("</think>") {
                    format!("<think></think>{raw_content}")
                } else {
                    raw_content
                };

                let keep_thinking =
                    !(opts.truncate_history_thinking && (idx as isize) < last_user_idx);
                let final_c = if keep_thinking {
                    content.trim().to_string()
                } else if let Some(pos) = content.rfind("</think>") {
                    format!("<think></think>{}", &content[pos + "</think>".len()..])
                        .trim()
                        .to_string()
                } else {
                    content.trim().to_string()
                };

                out.push_str("<|im_start|>assistant\n");
                out.push_str(&final_c);
                if let Some(ref tcs) = m.tool_calls {
                    if !tcs.is_empty() {
                        if !final_c.is_empty() {
                            out.push('\n');
                        }
                        for tc in tcs {
                            let f = tc.get("function").unwrap_or(tc);
                            let fname = f.get("name").and_then(|x| x.as_str()).unwrap_or("");
                            out.push_str(&format!("<tool_call>\n<function={fname}>\n"));
                            if let Some(args) = f.get("arguments") {
                                let args_obj = match args {
                                    Value::Object(o) => Some(o.clone()),
                                    Value::String(s) => serde_json::from_str(s).ok(),
                                    _ => None,
                                };
                                if let Some(obj) = args_obj {
                                    for (ak, av) in obj {
                                        let v_str = match av {
                                            Value::String(s) => s,
                                            other => other.to_string(),
                                        };
                                        out.push_str(&format!(
                                            "<parameter={ak}>\n{v_str}\n</parameter>\n"
                                        ));
                                    }
                                }
                            }
                            out.push_str("</function>\n</tool_call>\n");
                        }
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "user" | "system" => {
                out.push_str("<|im_start|>");
                out.push_str(&m.role);
                out.push('\n');
                out.push_str(&content_to_string(m.content.as_ref()));
                if m.role == "user" && (idx as isize) == last_user_idx && opts.medium_effort {
                    out.push_str("\n\n{reasoning effort: efficient}");
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                let prev_is_tool = idx > 0 && loop_msgs[idx - 1].role == "tool";
                let next_is_tool = idx + 1 < loop_msgs.len() && loop_msgs[idx + 1].role == "tool";
                if !prev_is_tool {
                    out.push_str("<|im_start|>user\n");
                }
                out.push_str("<tool_response>\n");
                out.push_str(&content_to_string(m.content.as_ref()));
                out.push_str("\n</tool_response>\n");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            other => {
                out.push_str("<|im_start|>");
                out.push_str(other);
                out.push('\n');
                out.push_str(&content_to_string(m.content.as_ref()));
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if opts.enable_thinking {
        out.push_str("<|im_start|>assistant\n<think>\n");
    } else {
        out.push_str("<|im_start|>assistant\n<think></think>");
    }
    out
}

/// Parse `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` blocks.
pub fn extract_tool_calls(text: &str) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut cleaned = String::new();
    let mut rest = text;
    let mut idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        cleaned.push_str(&rest[..start]);
        let after_start = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_start.find("</tool_call>") else {
            cleaned.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let block = &after_start[..end];
        if let Some(f_start) = block.find("<function=") {
            let f_after = &block[f_start + "<function=".len()..];
            if let Some(gt) = f_after.find('>') {
                let fname = f_after[..gt].trim().to_string();
                let body = &f_after[gt + 1..];
                let body = body.split("</function>").next().unwrap_or(body);
                let mut args = serde_json::Map::new();
                let mut prem = body;
                while let Some(ps) = prem.find("<parameter=") {
                    let pa = &prem[ps + "<parameter=".len()..];
                    let Some(pgt) = pa.find('>') else { break };
                    let pname = pa[..pgt].trim().to_string();
                    let pbody = &pa[pgt + 1..];
                    let Some(pend) = pbody.find("</parameter>") else { break };
                    let pval_raw = pbody[..pend].trim();
                    let pval = serde_json::from_str::<Value>(pval_raw)
                        .unwrap_or_else(|_| json!(pval_raw));
                    args.insert(pname, pval);
                    prem = &pbody[pend + "</parameter>".len()..];
                }
                idx += 1;
                calls.push(ParsedToolCall {
                    id: format!("call_dory2_{idx}"),
                    kind: "function".to_string(),
                    function: ParsedFunctionCall {
                        name: fname,
                        arguments: Value::Object(args).to_string(),
                    },
                });
            }
        }
        rest = &after_start[end + "</tool_call>".len()..];
    }
    cleaned.push_str(rest);
    (cleaned.trim().to_string(), calls)
}

/// Split completed generation into `(reasoning_content, content, tool_calls)`.
pub fn parse_assistant_output(
    raw: &str,
    started_in_thinking: bool,
) -> (Option<String>, String, Vec<ParsedToolCall>) {
    let (reasoning, body) = if started_in_thinking {
        if let Some(end_idx) = raw.find("</think>") {
            let r = raw[..end_idx].trim().to_string();
            let b = raw[end_idx + "</think>".len()..].to_string();
            (if r.is_empty() { None } else { Some(r) }, b)
        } else {
            // Model spent its entire token budget inside <think>
            (Some(raw.trim().to_string()), String::new())
        }
    } else if let Some(s_idx) = raw.find("<think>") {
        let after = &raw[s_idx + "<think>".len()..];
        if let Some(e_idx) = after.find("</think>") {
            let r = after[..e_idx].trim().to_string();
            let b = format!("{}{}", &raw[..s_idx], &after[e_idx + "</think>".len()..]);
            (if r.is_empty() { None } else { Some(r) }, b)
        } else {
            (None, raw.to_string())
        }
    } else {
        (None, raw.to_string())
    };

    let (clean_content, tool_calls) = extract_tool_calls(&body);
    (reasoning, clean_content, tool_calls)
}

/// Incremental streaming splitter for `<think>` vs `content`.
pub struct ThinkStreamSplitter {
    in_thinking: bool,
    pending: String,
}

impl ThinkStreamSplitter {
    pub fn new(started_in_thinking: bool) -> Self {
        Self {
            in_thinking: started_in_thinking,
            pending: String::new(),
        }
    }

    /// Push a UTF-8 delta, returning `(reasoning_delta, content_delta)`.
    pub fn push(&mut self, delta: &str) -> (String, String) {
        self.pending.push_str(delta);
        let mut r_out = String::new();
        let mut c_out = String::new();

        loop {
            if self.in_thinking {
                if let Some(idx) = self.pending.find("</think>") {
                    r_out.push_str(&self.pending[..idx]);
                    self.pending.drain(..idx + "</think>".len());
                    self.in_thinking = false;
                    continue;
                }
                // Hold up to 7 bytes in case "</think>" spans chunks
                let safe = self.safe_prefix_len("</think>");
                if safe > 0 {
                    r_out.push_str(&self.pending[..safe]);
                    self.pending.drain(..safe);
                }
                break;
            } else {
                c_out.push_str(&self.pending);
                self.pending.clear();
                break;
            }
        }
        (r_out, c_out)
    }

    pub fn flush(&mut self) -> (String, String) {
        if self.pending.is_empty() {
            return (String::new(), String::new());
        }
        let rem = std::mem::take(&mut self.pending);
        if self.in_thinking {
            (rem, String::new())
        } else {
            (String::new(), rem)
        }
    }

    fn safe_prefix_len(&self, tag: &str) -> usize {
        let max_hold = tag.len().saturating_sub(1);
        if self.pending.len() <= max_hold {
            return 0;
        }
        let mut cut = self.pending.len() - max_hold;
        while cut > 0 && !self.pending.is_char_boundary(cut) {
            cut -= 1;
        }
        cut
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_chat_and_thinking_prompt() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(json!("Be concise.")),
                reasoning_content: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(json!("2+2?")),
                reasoning_content: None,
                tool_calls: None,
            },
        ];
        let p = render_chat_prompt(&msgs, &[], &TemplateOptions::default());
        assert!(p.starts_with("<|im_start|>system\nBe concise.<|im_end|>\n"));
        assert!(p.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn parses_thinking_and_tool_calls() {
        let raw = "Step 1</think>I'll check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call>";
        let (r, c, tcs) = parse_assistant_output(raw, true);
        assert_eq!(r.as_deref(), Some("Step 1"));
        assert_eq!(c, "I'll check.");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].function.name, "get_weather");
        assert!(tcs[0].function.arguments.contains("NYC"));
    }
}
