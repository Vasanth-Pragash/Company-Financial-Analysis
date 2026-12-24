const $ = id => document.getElementById(id);
const state = {chat:null, messages:[], chatRows:[], more:false, older:false, loading:false, selection:0, searchVersion:0, pending:null, actionId:null, actionType:null, companies:[]};
const colors = ["#247b66","#3876b5","#b67738","#915ca5","#cc535e","#789044","#568e9b","#526177"];
let pollTimer, searchTimer;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function show(node, visible) { node.classList.toggle("hidden",!visible); }
async function api(url, method="GET", data) {
  const response = await fetch(url,{method,headers:{"Content-Type":"application/json","X-Query-Client":"local"},...(data!==undefined?{body:JSON.stringify(data)}:{})});
  let result;
  try { result = await response.json(); } catch { throw new Error("The local server did not return a response."); }
  if (!response.ok) throw new Error(result.error || "The request could not be completed.");
  return result;
}
function notice(text="",success=false) {
  $("notice").textContent=text; $("notice").classList.toggle("success",success); show($("notice"),!!text);
}
function updateComposer() {
  $("send").disabled=state.loading || !!state.pending || !$("question").value.trim();
  $("composer-hint").textContent=state.pending?"Research in progress — you can switch chats":"Enter to send · Shift+Enter for a new line";
}
function updateWorkbookAttachment() {
  const file=$("workbook-file").files[0];
  $("workbook-name").textContent=file?file.name:"";
  show($("clear-workbook"),!!file);
}
function sidebar(open) {
  $("sidebar").classList.toggle("open",open); $("backdrop").classList.toggle("open",open);
}
function bottom() { $("conversation").scrollTop=$("conversation").scrollHeight; }
function nearBottom() {
  const view=$("conversation"); return view.scrollHeight-view.scrollTop-view.clientHeight<170;
}
function dateLabel(date) {
  return new Date(date).toLocaleTimeString([], {hour:"numeric",minute:"2-digit"});
}
function getTitle() {
  $("chat-title").textContent=state.chat?.title || "New conversation";
  show($("chat-menu"),!!state.chat);
  document.title=state.chat?state.chat.title+" · Company Financial Analysis":"Company Financial Analysis";
}
function setView() {
  show($("welcome"),!state.messages.length); getTitle(); updateComposer();
}

async function loadChats(append=false) {
  const version=++state.searchVersion;
  const q=$("search").value.trim();
  const offset=append?state.chatRows.length:0;
  try {
    const data=await api("/api/chats?offset="+offset+"&q="+encodeURIComponent(q));
    if (version!==state.searchVersion) return;
    state.chatRows=append?state.chatRows.concat(data.chats):data.chats;
    state.more=data.more; renderChats();
  } catch(error) { notice(error.message); }
}
function renderChats() {
  const container=$("history"); container.replaceChildren();
  if (!state.chatRows.length) container.append(el("div","history-empty",$("search").value?"No matching conversations":"Your conversations will appear here."));
  for (const chat of state.chatRows) {
    const row=el("div","chat-row"+(state.chat?.id===chat.id?" active":""));
    const button=el("button","chat-select"); button.title=chat.title;
    button.append(el("span","chat-symbol","◫"),el("span","chat-name",chat.title));
    button.addEventListener("click",()=>openChat(chat.id));
    const action=el("button","chat-action","···"); action.setAttribute("aria-label","Actions for "+chat.title);
    action.onclick=()=>openMenu(chat.id);
    row.append(button,action); container.append(row);
  }
  show($("load-chats"),state.more);
}
function stopPoll() { clearTimeout(pollTimer); state.pending=null; }
function newChat() {
  ++state.selection; stopPoll(); state.chat=null; state.messages=[]; state.older=false; state.loading=false;
  localStorage.removeItem("query-v3-active-chat"); $("thread").replaceChildren(); $("question").value="";
  $("workbook-file").value="";updateWorkbookAttachment();
  notice(); setView(); renderChats(); sidebar(false); $("question").focus();
}
async function openChat(id) {
  const version=++state.selection; stopPoll(); notice(); sidebar(false); state.loading=true; updateComposer();
  // Clear the previous conversation immediately rather than showing its data under a new title.
  state.chat=null; state.messages=[]; $("thread").replaceChildren(); getTitle();
  $("workbook-file").value="";updateWorkbookAttachment();
  try {
    const data=await api("/api/chats/"+id+"/messages");
    if (version!==state.selection) return;
    state.chat=data.chat; state.messages=data.messages; state.older=data.more; $("question").value="";
    localStorage.setItem("query-v3-active-chat",id);
    renderThread(); renderChats(); monitorActive(); setView();
    requestAnimationFrame(bottom);
  } catch(error) {
    if (version===state.selection) { localStorage.removeItem("query-v3-active-chat"); notice(error.message); setView(); }
  } finally {
    if (version===state.selection) { state.loading=false; updateComposer(); }
  }
}
function renderThread() {
  $("thread").replaceChildren();
  if (state.older && state.messages.length) {
    const more=el("button","text-button load-older","Load earlier messages");
    more.onclick=loadOlder; $("thread").append(more);
  }
  for (const message of state.messages) $("thread").append(renderMessage(message));
  setView();
}
async function loadOlder() {
  if (!state.chat || !state.messages.length) return;
  const chatId=state.chat.id, earliest=state.messages[0].seq;
  const view=$("conversation"), height=view.scrollHeight, top=view.scrollTop;
  try {
    const data=await api("/api/chats/"+chatId+"/messages?before="+earliest);
    if (state.chat?.id!==chatId) return;
    state.messages=data.messages.concat(state.messages); state.older=data.more; renderThread();
    requestAnimationFrame(()=>{view.scrollTop=top+view.scrollHeight-height;});
  } catch(error) {notice(error.message);}
}
function renderMessage(message) {
  const article=el("article","message "+(message.role==="user"?"user-message":"assistant-message"));
  article.dataset.id=message.id;
  if (message.role==="user") {
    article.append(el("div","user-content",message.content)); return article;
  }
  article.append(el("div","assistant-avatar","C"));
  const main=el("div","message-main"), label=el("div","message-label","Company Financial Analysis");
  label.append(el("span","message-time",dateLabel(message.created))); main.append(label);
  if (["queued","running"].includes(message.status)) {
    const progress=el("div","progress-card"); progress.append(el("span","spinner"),el("span","progress-text",message.progress||"Researching your question…"));
    main.append(progress); article.append(main); return article;
  }
  const answer=el("div","answer"+(message.status==="error"?" answer-error":""));
  // Server renders Markdown with raw HTML and external images disabled.
  answer.innerHTML=message.html;
  for (const table of answer.querySelectorAll("table")) {
    const scroll=el("div","table-scroll"); table.before(scroll); scroll.append(table);
    scroll.tabIndex=0; scroll.setAttribute("aria-label","Scrollable financial table");
  }
  if (message.stale_sources?.length) main.append(el("div","document-warning","Source review warning: one or more cited reports were changed, reclassified, excluded or deleted. Re-run this research before using the saved answer or workbook. " + message.stale_sources.join("; ")));
  main.append(answer);
  for (const chart of message.charts||[]) main.append(renderChart(chart));
  if (message.download) {
    const download=el("a","download","↓  Download Excel workbook"); download.href="/api/messages/"+message.id+"/download"; main.append(download);
  }
  if (message.sources?.length) main.append(renderSources(message));
  if (message.audit_html) {
    const audit=el("details","sources-detail"), detail=el("div","answer");
    audit.append(el("summary","","Detailed evidence and review notes"),detail);
    detail.innerHTML=message.audit_html;main.append(audit);
  }
  const previous=state.messages.find(item=>item.seq===message.seq-1 && item.role==="user");
  if (message.standalone && previous && message.standalone!==previous.content) {
    const context=el("details","context-detail");context.append(el("summary","","Resolved follow-up context"),el("p","",message.standalone)); main.append(context);
  }
  const tools=el("div","message-tools");
  const copy=el("button","text-button","Copy response");
  copy.onclick=async()=>{try{await navigator.clipboard.writeText(message.content);copy.textContent="Copied";setTimeout(()=>copy.textContent="Copy response",1200);}catch{notice("Clipboard unavailable. Select and copy the answer instead.");}};
  tools.append(copy);
  if (message.status==="error" && previous) {
    const retry=el("button","text-button","Retry question"); retry.onclick=()=>{ $("question").value=previous.content; updateComposer(); $("question").focus(); }; tools.append(retry);
  }
  main.append(tools); article.append(main); return article;
}
function renderSources(message) {
  const section=el("section");
  const imageIndex=message.sources.findIndex(source=>source.preview);
  if (message.visual_request && !message.charts.length && imageIndex>=0) {
    const source=message.sources[imageIndex], inline=el("button","source-card preview-inline");
    const image=el("img","source-thumbnail");image.loading="lazy"; image.alt="Original cited report page";
    image.src="/api/messages/"+message.id+"/source/"+imageIndex;
    image.onerror=()=>image.remove();
    inline.append(el("span","source-company","Original source page"),image,el("span","source-file",source.file),el("span","source-location",source.location+" · Open full preview"));
    inline.onclick=()=>openPreview(message.id,source,imageIndex); section.append(inline);
  }
  const details=el("details","sources-detail");
  details.append(el("summary","",message.sources.length+" cited source"+(message.sources.length===1?"":"s")+" — inspect original evidence"));
  // Defer large source-card lists until expanded.
  details.addEventListener("toggle",()=>{
    if (!details.open || details.querySelector(".sources-grid")) return;
    const grid=el("div","sources-grid");
    message.sources.forEach((source,index)=>{
      const card=el(source.preview?"button":"div","source-card");
      card.append(el("span","source-company",`Source ${index+1} · ${source.company}`),el("span","source-file",source.file),el("span","source-location",source.location+(source.preview?" · View page ↗":"")));
      if (source.preview) card.onclick=()=>openPreview(message.id,source,index);
      grid.append(card);
    }); details.append(grid);
  }); section.append(details); return section;
}
function openPreview(id,source,index) {
  $("preview-title").textContent=source.file;
  $("preview-location").textContent=source.company+" · "+source.location;
  const body=$("preview-body"); body.replaceChildren(el("p","","Rendering original report page…"));
  $("preview-dialog").showModal();
  const image=el("img");image.alt=source.file+" — "+source.location;
  image.onload=()=>body.replaceChildren(image);
  image.onerror=()=>body.replaceChildren(el("p","","This page could not be rendered. The report may have moved or changed; slide previews also require LibreOffice."));
  image.src="/api/messages/"+id+"/source/"+index;
}

function formatNumber(value) {
  return Number(value).toLocaleString(undefined,{maximumFractionDigits:4});
}
function renderChart(chart) {
  const card=el("section","chart-card"), area=el("div","chart-area");
  card.append(el("h3","chart-title",chart.title),el("p","chart-unit",chart.unit+" · "+chart.scope+" scope"));
  const canvas=el("canvas"); canvas.setAttribute("role","img"); canvas.setAttribute("aria-label",chart.title+" in "+chart.unit+" by company and period. Exact values appear below.");
  area.append(canvas); card.append(area); canvas.chart=chart;
  const legend=el("div","chart-legend");
  chart.series.forEach((series,i)=>{
    const item=el("div","legend-item"), swatch=el("span","legend-swatch"); swatch.style.backgroundColor=colors[i%colors.length];
    item.append(swatch,el("span","",series.name));legend.append(item);
  });card.append(legend,el("p","chart-caption","Charted from verified or parsed source values. Missing or conflicting observations are omitted; check source-status flags and adjustment notes in the answer and chart data."));
  const values=el("details","chart-data"); values.append(el("summary","","View chart data"));
  const scroll=el("div","table-scroll"), table=el("table","data-table"), head=el("thead"), row=el("tr");
  row.append(el("th","","Period")); chart.series.forEach(series=>row.append(el("th","",series.name))); head.append(row);table.append(head);
  const body=el("tbody");
  chart.periods.forEach((period,i)=>{
    const tr=el("tr");tr.append(el("td","",period));
    chart.series.forEach(series=>{
      const value=series.values[i]===null?"-":formatNumber(series.values[i]);
      const note=series.notes?.[i];
      const td=el("td","",value);
      if(note && series.values[i]!==null) td.append(el("p","chart-caption",note));
      tr.append(td);
    });
    body.append(tr);
  });table.append(body);scroll.append(table);values.append(scroll);card.append(values);
  requestAnimationFrame(()=>drawChart(canvas)); return card;
}
function drawChart(canvas) {
  if (!canvas.isConnected) return;
  const chart=canvas.chart, ctx=canvas.getContext("2d"), area=canvas.parentElement;
  const n=chart.periods.length, numSeries=chart.series.length, bar=chart.type==="bar";
  const width=Math.max(area.clientWidth,bar?numSeries*77+100:Math.min(3200,n*66+100),300);
  const height=260, ratio=Math.min(window.devicePixelRatio||1,2);
  canvas.width=width*ratio; canvas.height=height*ratio;canvas.style.width=width+"px";canvas.style.height=height+"px";ctx.scale(ratio,ratio);
  const values=chart.series.flatMap(series=>series.values.filter(v=>v!==null));
  const low=Math.min(...values,...(bar?[0]:[])),high=Math.max(...values,...(bar?[0]:[]));
  const spread=high-low || Math.abs(high)*.2 || 1; const min=bar?Math.min(0,low-spread*.08):low-spread*.12;
  const max=bar?Math.max(0,high+spread*.08):high+spread*.12;
  const left=81,right=20,top=14,bottom=44,w=width-left-right,h=height-top-bottom;
  const y=v=>top+(max-v)/(max-min)*h;
  const x=i=>left+(n===1?w/2:i*w/(n-1));
  ctx.font="11px Segoe UI, sans-serif";ctx.lineWidth=1;
  for(let i=0;i<=4;i++){
    const v=min+(max-min)*i/4, yy=y(v);
    ctx.strokeStyle="#e5ebe7";ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(width-right,yy);ctx.stroke();
    ctx.fillStyle="#73877d";ctx.textAlign="right";ctx.textBaseline="middle";ctx.fillText(formatNumber(v),left-8,yy);
  }
  if(min<0 && max>0){ctx.strokeStyle="#b5c5bd";ctx.beginPath();ctx.moveTo(left,y(0));ctx.lineTo(width-right,y(0));ctx.stroke();}
  chart.periods.forEach((period,i)=>{
    if(i%Math.max(1,Math.ceil(n/(w/62)))!==0 && i!==n-1)return;
    ctx.fillStyle="#718178";ctx.textBaseline="top";ctx.textAlign=i===0&&n>1?"left":i===n-1&&n>1?"right":"center";
    ctx.fillText(period,x(i),height-bottom+12);
  });
  if(bar){
    const slots=w/(numSeries+1), size=Math.min(55,slots*.66);
    chart.series.forEach((series,j)=>{
      const value=series.values[0];if(value===null)return;
      const xx=left+slots*(j+1),yy=y(value),baseline=y(0);
      ctx.fillStyle=colors[j%colors.length];ctx.fillRect(xx-size/2,Math.min(yy,baseline),size,Math.max(1,Math.abs(yy-baseline)));
      ctx.textAlign="center";ctx.textBaseline=value<0?"top":"bottom";ctx.font="11px Segoe UI, sans-serif";ctx.fillText(formatNumber(value),xx,yy+(value<0?4:-4));
    });
  }else{
    chart.series.forEach((series,j)=>{
      ctx.strokeStyle=colors[j%colors.length];ctx.fillStyle=colors[j%colors.length];ctx.lineWidth=2.1;ctx.beginPath();let started=false;
      series.values.forEach((value,i)=>{if(value===null){started=false;return;}if(!started){ctx.moveTo(x(i),y(value));started=true;}else ctx.lineTo(x(i),y(value));});ctx.stroke();
      series.values.forEach((value,i)=>{if(value===null)return;ctx.beginPath();ctx.arc(x(i),y(value),3.3,0,Math.PI*2);ctx.fill();});
    });
  }
}

function monitorActive() {
  stopPoll();
  const pending=state.messages.find(message=>["queued","running"].includes(message.status));
  if (!pending) {updateComposer();return;}
  state.pending=pending.id; updateComposer();
  pollTimer=setTimeout(poll,1000);
}
async function poll() {
  const id=state.pending, selection=state.selection;if(!id)return;
  try{
    const updated=await api("/api/messages/"+id);
    if(selection!==state.selection || id!==state.pending)return;
    const i=state.messages.findIndex(message=>message.id===id);if(i<0)return;
    state.messages[i]=updated;
    const node=$("thread").querySelector('[data-id="'+id+'"]'), scroll=nearBottom();
    if(["queued","running"].includes(updated.status)){
      if(node)node.querySelector(".progress-text").textContent=updated.progress||"Researching your question…";
      pollTimer=setTimeout(poll,1500);
    }else{
      if(node)node.replaceWith(renderMessage(updated));
      stopPoll();updateComposer();loadChats();
      if(scroll)requestAnimationFrame(bottom);
    }
  }catch(error){if(selection===state.selection&&id===state.pending){notice("Connection interrupted. Reconnecting…");pollTimer=setTimeout(poll,3000);}}
}
async function submit(event) {
  event?.preventDefault();
  const question=$("question").value.trim(); if(!question||state.pending||state.loading)return;
  state.loading=true;updateComposer();notice();
  const selection=state.selection;
  try {
    let chat=state.chat;
    if(!chat)chat=await api("/api/chats","POST",{});
    if(selection!==state.selection){loadChats();return;}
    state.chat=chat;localStorage.setItem("query-v3-active-chat",chat.id);
    const workbook=$("workbook-file").files[0];
    if(workbook) {
      const form=new FormData();form.append("question",question);form.append("workbook",workbook);
      const response=await fetch("/api/chats/"+chat.id+"/messages",{method:"POST",headers:{"X-Query-Client":"local"},body:form});
      const result=await response.json();if(!response.ok)throw new Error(result.error||"Workbook upload failed.");
    } else await api("/api/chats/"+chat.id+"/messages","POST",{question});
    if(selection!==state.selection){loadChats();return;}
    $("question").value="";
    $("workbook-file").value="";updateWorkbookAttachment();
    const data=await api("/api/chats/"+chat.id+"/messages");
    if(selection!==state.selection)return;
    state.chat=data.chat;state.messages=data.messages;state.older=data.more;
    renderThread();monitorActive();loadChats();requestAnimationFrame(bottom);
  } catch(error) {if(selection===state.selection)notice(error.message);}
  finally{if(selection===state.selection){state.loading=false;updateComposer();$("question").focus();}}
}
function openMenu(id) {state.actionId=id;$("menu-dialog").showModal();}
let exporting=false, importing=false;
async function exportChats(chatId=null) {
  if(exporting)return;
  exporting=true;$("export-chats").disabled=true;$("backup-reminder").disabled=true;
  notice("Preparing your chat backup…",true);
  try {
    const url=chatId?"/api/chats/"+encodeURIComponent(chatId)+"/export":"/api/backups/export";
    const response=await fetch(url,{headers:{"X-Query-Client":"local"}});
    if(!response.ok) {
      const data=await response.json().catch(()=>({}));
      throw new Error(data.error||"Could not create the backup.");
    }
    const filename=response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1]||"Company-Financial-Analysis-chats.zip";
    const objectUrl=URL.createObjectURL(await response.blob()), link=el("a");
    link.href=objectUrl;link.download=filename;document.body.append(link);link.click();link.remove();
    setTimeout(()=>URL.revokeObjectURL(objectUrl),30000);
    notice("Backup ready. Store the downloaded ZIP somewhere safe; it contains your private chat data.",true);
    sidebar(false);
  }catch(error){notice(error.message);sidebar(false);}
  finally{exporting=false;$("export-chats").disabled=false;$("backup-reminder").disabled=false;}
}
function openImport() {
  if(importing)return;
  $("backup-file").value="";$("import-status").textContent="";$("import-confirm").disabled=true;
  $("import-dialog").showModal();sidebar(false);
}
async function importChats() {
  const file=$("backup-file").files[0];if(!file||importing)return;
  if(file.size>128*1024*1024){$("import-status").textContent="This backup exceeds the 128 MiB archive limit.";return;}
  importing=true;$("import-confirm").disabled=true;$("import-cancel").disabled=true;$("backup-file").disabled=true;
  $("import-status").textContent="Validating and restoring your backup…";
  try {
    const response=await fetch("/api/backups/import",{method:"POST",headers:{"Content-Type":"application/zip","X-Query-Client":"local"},body:file});
    const result=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(result.error||"Could not restore this backup.");
    $("import-dialog").close();$("search").value="";
    await loadChats();
    if(result.chat_ids?.length)await openChat(result.chat_ids[0]);
    let summary=`Restored ${result.chats} conversation${result.chats===1?"":"s"}, ${result.messages} messages and ${result.workbooks} workbooks. Existing chats were preserved.`;
    if(result.unavailable_previews)summary+=` ${result.unavailable_previews} original page preview(s) require the matching indexed reports.`;
    if(result.warnings?.length)summary+=" "+result.warnings.join(" ");
    notice(summary,true);
  }catch(error){$("import-status").textContent=error.message;}
  finally{importing=false;$("import-confirm").disabled=!$("backup-file").files.length;$("import-cancel").disabled=false;$("backup-file").disabled=false;}
}
function openAction(type) {
  $("menu-dialog").close();state.actionType=type;
  const chat=state.chatRows.find(c=>c.id===state.actionId)||state.chat;
  $("action-title").textContent=type==="delete"?"Delete conversation?":"Rename conversation";
  $("action-description").textContent=type==="delete"?"This permanently removes the messages and generated workbook downloads from this conversation. Your financial index and source documents are not affected.":"Choose a name that helps you find this conversation later.";
  $("action-confirm").textContent=type==="delete"?"Delete":"Save";
  $("action-confirm").classList.toggle("danger",type==="delete");show($("rename-title"),type==="rename");
  $("rename-title").value=chat?.title||"";$("action-dialog").showModal();if(type==="rename")$("rename-title").select();
}
async function confirmAction() {
  try{
    const id=state.actionId;
    if(state.actionType==="delete"){
      await api("/api/chats/"+id,"DELETE");if(state.chat?.id===id)newChat();
    }else{
      const chat=await api("/api/chats/"+id,"PATCH",{title:$("rename-title").value});
      if(state.chat?.id===id){state.chat=chat;getTitle();}
    }
    $("action-dialog").close();loadChats();
  }catch(error){$("action-dialog").close();notice(error.message);}
}
function buildSuggestions(companies) {
  const first=companies[0]||"an indexed company",second=companies[1]||"its peers";
  const bank=companies.find(name=>/bank|KVB|CUB/i.test(name));
  const items=[
    ["▥","Compare companies","Compare ROE and ROA across companies","Compare the latest reported ROE and ROA for "+first+" and "+second+"."],
    ["↗","Explore a financial trend","Chart performance across fiscal years","Show a chart of "+(bank?"NIM":"revenue")+" for "+(bank||first)+" from FY2023 to FY2026."],
    ["≋","Read management commentary","Research outlook, growth and risks","Summarize the latest management outlook for "+first+" using the earnings calls and investor presentations."],
    ["▤","Review financial statements","Retrieve the latest reported balance sheet","What is the latest balance sheet for "+first+"?"],
  ];
  $("suggestions").replaceChildren();
  for(const [icon,title,description,prompt] of items){
    const button=el("button","suggestion"), body=el("span","suggestion-text");
    body.append(el("strong","",title),el("span","",description));button.append(el("span","suggestion-icon",icon),body,el("span","suggestion-arrow","↗"));
    button.onclick=()=>{$("question").value=prompt;updateComposer();$("question").focus();};
    $("suggestions").append(button);
  }
}
async function loadInfo() {
  try {
    const info=await api("/api/info");state.companies=info.companies;$("model").textContent=info.model;
    $("signal").classList.toggle("ready",info.available);
    $("index-status").textContent=info.available?"Financial index ready":"No indexed documents";
    $("index-count").textContent=info.available?info.companies.length+" companies · "+info.files+" documents":"Run ingest_v3 to index reports.";
    $("index-companies").textContent=info.companies.join(" · ");buildSuggestions(info.companies);
  }catch(error){$("index-status").textContent="Index unavailable";buildSuggestions([]);}
}
$("new-chat").onclick=newChat;$("menu").onclick=()=>sidebar(true);$("backdrop").onclick=()=>sidebar(false);
$("chat-menu").onclick=()=>state.chat&&openMenu(state.chat.id);$("menu-cancel").onclick=()=>$("menu-dialog").close();
$("rename-menu").onclick=()=>openAction("rename");$("delete-menu").onclick=()=>openAction("delete");
$("export-menu").onclick=()=>{$("menu-dialog").close();exportChats(state.actionId);};
$("export-chats").onclick=()=>exportChats();$("backup-reminder").onclick=()=>exportChats();$("import-chats").onclick=openImport;
$("backup-file").onchange=()=>{$("import-confirm").disabled=!$("backup-file").files.length;$("import-status").textContent="";};
$("import-cancel").onclick=()=>$("import-dialog").close();$("import-confirm").onclick=importChats;
$("import-dialog").addEventListener("cancel",event=>{if(importing)event.preventDefault();});
$("action-cancel").onclick=()=>$("action-dialog").close();$("action-confirm").onclick=confirmAction;
$("preview-close").onclick=()=>$("preview-dialog").close();
$("load-chats").onclick=()=>loadChats(true);$("search").addEventListener("input",()=>{clearTimeout(searchTimer);searchTimer=setTimeout(loadChats,180);});
$("composer").addEventListener("submit",submit);$("question").addEventListener("input",updateComposer);
$("attach-workbook").onclick=()=>$("workbook-file").click();
$("workbook-file").onchange=updateWorkbookAttachment;
$("clear-workbook").onclick=()=>{$("workbook-file").value="";updateWorkbookAttachment();};
$("question").addEventListener("keydown",event=>{if(event.key==="Enter"&&!event.shiftKey&&!event.isComposing){event.preventDefault();submit();}});
document.addEventListener("keydown",event=>{if((event.ctrlKey||event.metaKey)&&event.key.toLowerCase()==="k"){event.preventDefault();newChat();}});
let resizeTimer;window.addEventListener("resize",()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(()=>document.querySelectorAll(".chart-area canvas").forEach(drawChart),140);});
buildSuggestions([]);loadInfo();loadChats();
const previous=localStorage.getItem("query-v3-active-chat");if(previous)openChat(previous);else setView();


// Document management acts on one server-owned file at a time. Original files
// are never modified by these controls.
const docsState={rows:[], selected:null, busy:false};
const reviewDocStates=new Set(["uncertain","conflict","duplicate","possible_duplicate","legacy","trusted","missing","error"]);
const docLabels={verified:"Verified",correctable:"Corrected",approved:"Approved",trusted:"Not validated",legacy:"Not validated",uncertain:"Needs review",conflict:"Company conflict",duplicate:"Duplicate",possible_duplicate:"Possible duplicate",missing:"Missing original",error:"Indexing error",excluded:"Excluded",deleted:"Deleted"};
function documentStatus(text){$("documents-status").textContent=text;}
function documentBusy(busy){
  docsState.busy=busy;
  $("documents-dialog").querySelectorAll("button,input,select").forEach(node=>node.disabled=busy);
}
function visibleDocuments(){
  const filter=$("documents-filter").value, term=$("documents-search").value.trim().toLowerCase();
  return docsState.rows.filter(d=>{
    const m=d.metadata||{};
    const matches=filter==="all" || (filter==="review"?reviewDocStates.has(d.status):filter==="active"?d.indexed:filter==="changed"?!!d.changes?.length:d.status===filter);
    return matches && (!term || [d.source,d.path,d.assigned_company,d.expected_company,m.issuer,...(d.changes||[])].some(v=>String(v||"").toLowerCase().includes(term)));
  });
}
function docBadge(status){return el("span","doc-badge doc-"+status,docLabels[status]||status.replaceAll("_"," "));}
function documentSelection(d){
  return {...(d.id?{id:d.id}:{legacy_file_id:d.legacy_file_id}),expected_path:d.path,expected_digest:d.digest};
}
function ingestionWarning(d){
  const last=d.last_ingestion;
  if(last?.action==="reingest_failed")return "Last re-ingestion failed";
  if(last?.action==="reingest"&&(last.summary?.semantic_failures||last.summary?.vision_failures))return "Some pages require review";
  return "";
}
function renderDocumentList(){
  const list=$("documents-list"), rows=visibleDocuments();list.replaceChildren();
  const changed=rows.filter(d=>d.changes?.length).length;
  list.append(el("div","document-list-summary",`${rows.length} of ${docsState.rows.length} documents${changed?` · ${changed} with changes`:""}`));
  if(!rows.length){list.append(el("p","document-empty","No matching documents."));return;}
  for(const d of rows){
    const changes=d.changes||[], button=el("button","document-row"+(docsState.selected===d.path?" selected":"")+(changes.length?" document-row-changed":""));button.type="button";
    button.setAttribute("aria-pressed",String(docsState.selected===d.path));
    const top=el("div","document-row-top");top.append(el("strong","",d.source),docBadge(d.status));
    button.append(top,el("span","document-row-meta",`${d.assigned_company} · ${d.metadata?.reporting_period||"Period unconfirmed"} · ${d.indexed?`${d.pages} indexed pages`:"Not available to queries"}`));
    if(changes.length)button.append(el("span","document-row-change",`${changes[0]}${changes.length>1?` (+${changes.length-1} more)`:""}`));
    if(d.cleanup_pending)button.append(el("span","document-row-change","Embedding deletion pending"));
    else if(reviewDocStates.has(d.status)&&d.metadata?.issues?.length)button.append(el("span","document-row-issue",d.metadata.issues[0]));
    if(ingestionWarning(d))button.append(el("span","document-row-issue",ingestionWarning(d)));
    button.onclick=()=>{docsState.selected=d.path;renderDocumentList();renderDocumentDetail(d);};list.append(button);
  }
}
function documentField(label,value){const line=el("div","document-field");line.append(el("span","",label),el("strong","",value??"Unconfirmed"));return line;}
function docInput(label,value,type="text"){
  const wrap=el("label","doc-form-field",label), input=el("input");input.type=type;input.value=value??"";wrap.append(input);return [wrap,input];
}
function documentActions(d){
  const actions=el("div","document-detail-actions"), selection=documentSelection(d);
  const excluded=d.status==="excluded";
  if(d.indexed||excluded){
    const toggle=el("button",excluded?"primary":"secondary",excluded?"Include in all queries":"Exclude from all queries");
    toggle.type="button";
    toggle.onclick=()=>runDocumentAction(excluded?"restore":"exclude",selection,d.source);
    actions.append(toggle);
  }
  const reingest=el("button",excluded?"secondary":"primary",excluded?"Re-ingest & include":"Re-ingest file");reingest.type="button";
  reingest.onclick=()=>{if(confirm(`${excluded?"Re-ingest and include":"Re-ingest"} ${d.source}? This will revalidate and rebuild the selected file. Stop any running notebook ingestion first.`))runDocumentAction("reingest",selection,d.source);};
  actions.append(reingest);
  if(d.status!=="deleted"||d.cleanup_pending){
    const remove=el("button","secondary danger-text",d.status==="deleted"?"Retry deletion":"Delete data & embeddings");remove.type="button";
    remove.onclick=()=>{if(confirm(`Delete all indexed data and embeddings for ${d.source}? The original file and prior chat answers remain. The file will not be re-indexed until you explicitly re-ingest it. Stop any running notebook ingestion first.`))runDocumentAction("delete",selection,d.source);};
    actions.append(remove);
  }
  return actions;
}
function documentEvidence(d){
  const m=d.metadata||{}, box=el("details","document-evidence"), summary=el("summary","","Validation evidence");box.append(summary);
  if(m.evidence)box.append(el("blockquote","document-quote",m.evidence));
  if(m.period_evidence)box.append(documentField("Period evidence",m.period_evidence));
  if(m.identifiers){const values=Object.entries(m.identifiers).filter(([,v])=>v?.length).map(([k,v])=>k.toUpperCase()+": "+v.join(", "));if(values.length)box.append(documentField("Printed identifiers",values.join(" | ")));}
  if(m.model_suggestion)box.append(documentField("Unconfirmed suggestion",Object.entries(m.model_suggestion).map(([k,v])=>`${k}: ${v}`).join(" | ")));
  return box.childElementCount>1?box:null;
}
function documentCorrection(d){
  // Manual confirmation remains available only for genuinely flagged files.
  // It is not part of the normal two-action workflow.
  if(!d.id||!["uncertain","conflict","duplicate","possible_duplicate","correctable"].includes(d.status))return null;
  const m=d.metadata||{}, box=el("details","document-evidence"), form=el("div","document-form");box.append(el("summary","","Correct metadata"),form);
  const [companyWrap,company]=docInput("Company identifier",d.assigned_company),[periodWrap,period]=docInput("Fiscal reporting period",m.reporting_period||""),[endWrap,end]=docInput("Fiscal year-end month",d.fiscal_end,"number");end.min=1;end.max=12;period.placeholder="e.g. Q1 FY2026";
  const typeWrap=el("label","doc-form-field","Document type"), type=el("select");for(const value of ["document","annual report","presentation","transcript","results"]){const option=el("option","",value);option.value=value;type.append(option);}type.value=m.document_type||"document";typeWrap.append(type);
  const approve=el("button","secondary","Confirm metadata");approve.type="button";
  approve.onclick=()=>{if(confirm("Confirm these identifiers for this exact file edition? The selected file may need re-ingestion."))runDocumentAction("approve",{...documentSelection(d),company:company.value,reporting_period:period.value,document_type:type.value,fiscal_end:Number(end.value)},d.source);};
  form.append(companyWrap,typeWrap,periodWrap,endWrap,approve);return box;
}
function lastIngestionText(item){
  const when=new Date(item.created).toLocaleString(), summary=item.summary;
  if(item.action==="native_indexed")return `${when} · ${summary}`;
  if(item.action==="reingest_failed")return `${when} · Re-ingestion failed: ${summary}`;
  const failures=summary.semantic_failures||summary.vision_failures||0;
  return `${when} · ${summary.files?"Re-ingested":"Not indexed"}${summary.files?` · ${summary.embedded_pages??0} pages newly embedded`:""}${failures?` · ${failures} page failures`:""}`;
}
function renderDocumentDetail(d){
  const detail=$("document-detail");detail.replaceChildren();const m=d.metadata||{};
  const heading=el("div","document-detail-head");heading.append(el("h3","",d.source),docBadge(d.status));detail.append(heading,documentActions(d));
  if(d.changes?.length){
    const box=el("div","document-changes"), list=el("ul");box.append(el("strong","","Changes detected"),list);
    for(const change of d.changes)list.append(el("li","",change));detail.append(box);
  }
  if(d.cleanup_pending)detail.append(el("p","document-warning","Embedding deletion is pending."));
  if(m.issues?.length&&d.status!=="deleted"){
    const list=el("ul","document-issues");for(const issue of m.issues)list.append(el("li","",issue));detail.append(list);
  }
  detail.append(documentField("Company",d.assigned_company),documentField("Detected issuer",m.issuer||"Unconfirmed"),documentField("Document type",m.document_type||"Unconfirmed"),documentField("Reporting period",m.reporting_period||"Unconfirmed"),documentField("Indexed pages",String(d.pages??0)),documentField("Index access",d.indexed?"Available to queries":"Not available to queries"),documentField("Original location",d.path));
  if(d.last_ingestion)detail.append(documentField("Last ingestion",lastIngestionText(d.last_ingestion)));
  const evidence=documentEvidence(d), correction=documentCorrection(d);if(evidence)detail.append(evidence);if(correction)detail.append(correction);
}
async function refreshDocuments(){
  const data=await api("/api/documents");docsState.rows=data.documents;renderDocumentList();
  const current=docsState.rows.find(d=>d.path===docsState.selected);
  if(current)renderDocumentDetail(current);else $("document-detail").replaceChildren(el("p","","Select a document to view its details."));
}
async function runDocumentAction(action,data,source){
  if(docsState.busy)return;documentBusy(true);
  const pending={reingest:`Re-ingesting ${source}… this may take several minutes.`,delete:`Deleting indexed data for ${source}…`,exclude:"Excluding file from all queries…",restore:"Checking file for inclusion…",approve:"Saving metadata…"};
  documentStatus(pending[action]);
  try{
    const result=(await api("/api/documents/"+action,"POST",data)).result;
    await refreshDocuments();await loadInfo();
    if(action==="reingest"){
      const failures=result.summary?.semantic_failures||result.summary?.vision_failures||0;
      documentStatus(result.indexed&&result.summary?.files?`Re-ingestion completed for ${source}.${failures?` ${failures} page(s) require review.`:""}`: `File is not available to queries: ${(result.issues||[]).join("; ")||docLabels[result.status]||result.status}.`);
    }else if(action==="delete"){
      documentStatus(result.pending?"Indexed data deleted; some embedding cleanup remains pending.":"Indexed data and embeddings deleted. Original file retained.");
    }else if(action==="exclude"){
      documentStatus("File excluded from all queries. Indexed data and embeddings retained.");
    }else if(action==="restore"){
      const current=docsState.rows.find(d=>d.path===docsState.selected);
      documentStatus(current?.indexed?"File included in all queries.":reviewDocStates.has(current?.status)?"File remains unavailable; review its validation status.":"File not yet indexed. Re-ingest to include it in queries.");
    }else documentStatus("Metadata confirmed. Re-ingest the file to update its index.");
    if(state.chat)openChat(state.chat.id);
  }catch(error){
    // A native checkpoint may have been saved before a later model failure.
    // Show the actual current file state rather than an outdated status.
    try{await refreshDocuments();await loadInfo();}catch{}
    documentStatus(error.message);
  }finally{documentBusy(false);}
}
$("documents-open").onclick=async()=>{sidebar(false);$("documents-dialog").showModal();documentStatus("Loading documents…");try{await refreshDocuments();documentStatus("");}catch(error){documentStatus(error.message);}};
$("documents-close").onclick=()=>$("documents-dialog").close();
$("documents-dialog").addEventListener("cancel",e=>{if(docsState.busy)e.preventDefault();});
$("documents-search").oninput=renderDocumentList;$("documents-filter").onchange=renderDocumentList;
