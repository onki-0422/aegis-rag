"use strict";
const $=id=>document.getElementById(id);
let record=null, position=-1, timer=null, busy=false;
function setBusy(value){busy=value;document.querySelectorAll("#submit,#reset,[data-task]").forEach(b=>b.disabled=value);}
const names={retrieval:"检索资料",generation:"生成与证据核对",planning:"选择对话技能",coverage:"评估待答项",evidence_tool:"读取证据",supplemental_retrieval:"补充查证",outcome:"本轮回复与问题状态"};
function replyLabel(r){if(["needs_clarification","missing_context"].includes(r.reason))return "需要补充信息";if(r.reason.startsWith("task_"))return "问题状态已更新";return {answered:"已依据资料答复",abstained:"资料尚不足",error:"查询未完成"}[r.status]||r.status;}
function node(tag,text,cls){const n=document.createElement(tag);n.textContent=text;if(cls)n.className=cls;return n;}
function renderTask(state){
  const el=$("taskState");el.replaceChildren();
  if(!state||!state.task_id){el.append(node("p","尚未开始。用户提供的信息用于理解问题，回答依据来自知识库。","muted"));return;}
  const phases={active:"处理中",awaiting_detail:"等待补充",answered:"已提供答复",resolved:"已结束"};
  el.append(node("strong",`${phases[state.phase]||state.phase} · ${state.goal}`));
  for(const [key,value] of Object.entries(state.details||{}))el.append(node("p",`${state.detail_labels?.[key]||key}：${value}（用户提供）`,"muted"));
  if(state.pending_question)el.append(node("p",state.pending_question));
}
function renderRuntimeContext(response) {
  const state = response.conversation_state;
  if (state) {
    const target = $("taskState");
    target.replaceChildren(node("strong", "当前目标（模型理解）：" + state.goal));
    if (state.objects?.length) target.append(node("p", state.objects.join("、")));
    for (const condition of state.user_constraints || []) {
      target.append(node("p", condition.name + "：" + condition.value + "（用户提供）"));
      target.append(node("blockquote", condition.quote));
    }
    if (state.pending_choice) target.append(node("p", state.pending_choice));
  }
  const coverage = response.evidence_coverage;
  const facts = coverage?.facts || [];
  const wording = Array.from(coverage?.user_question || "");
  $("coveragePanel").hidden = !facts.length;
  $("coverageFacts").replaceChildren();
  const labels = {supported: "有依据", missing: "未确认", conflicting: "资料存在分歧"};
  for (const fact of facts) {
    const label = fact.reason === "context_limit" ? "上下文容量不足，尚未确认" : labels[fact.status];
    const span = fact.request_span;
    const valid = span && Number.isInteger(span.start) && Number.isInteger(span.end)
      && span.start >= 0 && span.start < span.end && span.end <= wording.length;
    const title = valid ? wording.slice(span.start, span.end).join("") : "未绑定用户原话的查证项";
    $("coverageFacts").append(node("li", title + " — " + (label || fact.status)));
  }
}
document.querySelectorAll("[data-task]").forEach(b=>b.onclick=async()=>{
  if(busy)return;setBusy(true);
  try{const r=await api("/task",{action:b.dataset.task});renderTask(r.dialogue);
    const text={resolved:"已结束当前问题。",continue:"已保留当前问题和补充信息，请继续说明仍未解决的情况。",new_topic:"请告诉我新的问题。"}[b.dataset.task];
    $("messages").append(node("p",text,"answer"));$("question").focus();
    if(["new_topic","resolved"].includes(b.dataset.task))renderRuntimeContext({});
    if(b.dataset.task==="new_topic"){pause();record=null;$("sources").replaceChildren();$("timeline").replaceChildren();$("detail").textContent="新问题尚未开始。";}
  }catch(e){$("status").textContent=e.message;}finally{setBusy(false);}
});
async function api(path,body){const r=await fetch(path,{method:body===undefined?"GET":"POST",headers:{"Content-Type":"application/json"},body:body===undefined?undefined:JSON.stringify(body)});if(!r.ok){const error=await r.json().catch(()=>({}));throw Error(r.status===409&&typeof error.detail==="string"?error.detail:`请求未完成 (${r.status})，请检查登录和后端状态。`);}return r.json();}
function pause(){clearInterval(timer);timer=null;}
function show(i){if(!record||!record.events.length)return;position=Math.min(i,record.events.length-1);document.querySelectorAll("#timeline button").forEach((b,j)=>{b.classList.toggle("active",j===position);b.setAttribute("aria-current",String(j===position));});$("detail").textContent=JSON.stringify(record.events[position],null,2);}
function step(){if(!record)return;if(position>=record.events.length-1){pause();return;}show(position+1);}
function loadRecord(data){pause();record=data;position=-1;$("timeline").replaceChildren();data.events.forEach((e,i)=>{const li=node("li",""),b=node("button",`${i+1}. ${names[e.stage]||e.stage}`);b.onclick=()=>show(i);li.append(b);$("timeline").append(li);});show(data.events.length-1);$("status").textContent=`记录 ${data.trace_id.slice(0,8)} · ${data.kind}`;}
async function ask(question){if(busy)return;setBusy(true);$("status").textContent="正在等待后端结果…";$("messages").append(node("p",`你：${question}`));try{const data=await api("/chat",{question});const r=data.response;renderTask(r.status==="error"?null:data.dialogue);renderRuntimeContext(r);$("messages").append(node("p",`客服：${r.message}\n${replyLabel(r)}`,"answer"));$("sources").replaceChildren();if(!r.sources.length)$("sources").append(node("p","本次没有可展示的引用。","muted"));r.sources.forEach(s=>{const el=node("section","","source");el.append(node("strong",s.document),node("blockquote",s.claim),node("code",`规范化原文字符 [${s.start}, ${s.end})`));$("sources").append(el);});loadRecord(data);}catch(e){renderTask(null);renderRuntimeContext({});$("sources").replaceChildren();$("status").textContent=e.message;$("messages").append(node("p",e.message));}finally{setBusy(false);$("messages").scrollTop=$("messages").scrollHeight;}}
$("ask").onsubmit=e=>{e.preventDefault();if(busy)return;const q=$("question").value.trim();if(q){$("question").value="";ask(q);}};
function renderPresentation(p){
  const note=$("introNote");if(note)note.textContent=p.description;
  $("question").placeholder=p.placeholder;
  $("examples").replaceChildren();
  p.examples.forEach(item=>{const b=node("button",item.label);b.type="button";b.onclick=()=>{$("question").value=item.question;$("question").focus();};$("examples").append(b);});
}
document.querySelectorAll("[data-view]").forEach(b=>b.onclick=()=>{document.querySelectorAll(".view").forEach(v=>v.hidden=v.id!==b.dataset.view);document.querySelectorAll("[data-view]").forEach(x=>x.setAttribute("aria-pressed",String(x===b)));pause();});
$("reset").onclick=async()=>{if(busy)return;setBusy(true);try{await api("/reset",{});pause();record=null;renderTask(null);renderRuntimeContext({});$("messages").replaceChildren(node("p","会话已重置。","muted"));$("sources").replaceChildren();$("timeline").replaceChildren();$("detail").textContent="会话已重置。";$("status").textContent="仅重置当前用户的会话";}catch(e){$("status").textContent=e.message;}finally{setBusy(false);}};
$("play").onclick=()=>{pause();if(!record)return;position=-1;step();if(!$("motion").checked)timer=setInterval(step,Number($("speed").value));};$("pause").onclick=pause;$("step").onclick=()=>{pause();step();};$("speed").onchange=pause;
$("motion").checked=matchMedia("(prefers-reduced-motion: reduce)").matches;$("motion").onchange=()=>{document.body.classList.toggle("reduced",$("motion").checked);pause();};
function math(){const angle=Number($("angle").value)*Math.PI/180,x=Math.cos(angle),y=Math.sin(angle);$("queryVector").setAttribute("d",`M40 220L${40+200*x} ${220-200*y}`);$("math").textContent=`教学查询 q = [${x.toFixed(4)}, ${y.toFixed(4)}]\n文档 A = [1, 0]，文档 B = [0, 1]\n\ncos(q, d) = 点积 / (||q|| × ||d||)\n全部向量的长度为 1\nA 相似度 = ${x.toFixed(4)}\nB 相似度 = ${y.toFixed(4)}\n\n排序：${x>=y?"A → B":"B → A"}\n\n教学数值，不参与本次真实检索。`;}
$("angle").oninput=math;math();
api("/manifest").then(m=>{renderPresentation(m.presentation);$("snapshot").textContent=`已加载快照 ${m.snapshot.slice(0,12)} · ${m.method} / ${m.index} · ${m.chunk_count} 个索引单元 · 文档：${m.documents.join("、")}`;$("moduleDetail").textContent="启动时实际观测（非本次查询耗时）：\n"+JSON.stringify(m.preparation,null,2);m.modules.forEach(item=>{const b=node("button",`${item.path}\n${item.purpose}`);b.onclick=()=>{$("moduleDetail").textContent=`${item.path}\n\n${item.purpose}\n\n本次记录：\n${record?JSON.stringify(record.events,null,2):"尚未提问。此处显示模块关系说明。"}`;};$("modules").append(b);});}).catch(e=>{$("snapshot").textContent=e.message;});
