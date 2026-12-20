"""A self-contained reader: no server, remote scripts, or tracking."""

import json
from pathlib import Path

from .dataset import index_rows, load_dataset, read_jsonl


def write_viewer(data_dir, output):
    folder = Path(data_dir)
    questions, articles, metadata = load_dataset(folder)
    annotations = index_rows(read_jsonl(folder / "annotations/selection.jsonl"), "question_id")
    payload = {
        "questions": questions,
        "articles": articles,
        "metadata": metadata,
        "annotations": annotations,
    }
    # Escaping '<' prevents news text from terminating the JSON script element.
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PAGE.replace("__DATA__", encoded), encoding="utf-8")
    return {"output": str(path), "questions": len(questions), "articles": len(articles)}


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>新闻与市场反应 · 题卷</title>
<style>
:root{color-scheme:light;--ink:#243c39;--muted:#657771;--line:#dce4dd;--paper:#fffef9;--green:#24675b}
*{box-sizing:border-box}body{margin:0;background:#f1f3ed;color:var(--ink);font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}
header{padding:32px 5vw 22px;background:var(--paper);border-bottom:1px solid var(--line)}h1{font-size:28px;font-weight:650;margin:0 0 8px}header p{margin:0;color:var(--muted);font-size:14px}
.filters{display:flex;flex-wrap:wrap;gap:10px;margin-top:22px}input,select,button{font:inherit;border:1px solid var(--line);border-radius:7px;padding:8px 12px;background:white;color:var(--ink)}input{flex:1;min-width:220px}button{cursor:pointer}button:hover{border-color:var(--green)}button:disabled{opacity:.4;cursor:default}
main{display:grid;grid-template-columns:290px minmax(0,1fr);gap:28px;max-width:1400px;margin:28px auto;padding:0 5vw}nav{min-width:0}#count{font-size:13px;color:var(--muted);margin:0 0 12px}#list{max-height:75vh;overflow:auto}#list button{display:block;text-align:left;width:100%;margin-bottom:8px;font-size:13px;line-height:1.6}#list button.active{background:#e1eee5;border-color:var(--green)}
article{background:var(--paper);border:1px solid var(--line);border-radius:12px;padding:28px 34px;min-width:0}.eyebrow{font-size:13px;color:var(--green)}h2{font-size:23px;line-height:1.5;margin:10px 0 18px}h3{font-size:16px;margin:24px 0 8px}.focus{border-left:3px solid var(--green);padding:8px 16px;background:#edf4ed;white-space:pre-wrap}.context{white-space:pre-wrap;color:#435c52}.meta{font-size:13px;color:var(--muted);word-break:break-word}.source{white-space:pre-wrap;overflow-wrap:anywhere;font-size:15px;line-height:1.9}mark{background:#ffe6a3;color:inherit;padding:1px 0}mark.context-mark{background:#dceede}.pager{display:flex;justify-content:space-between;gap:10px;margin-bottom:16px}details{border-top:1px solid var(--line);margin-top:24px;padding-top:14px}summary{cursor:pointer;font-weight:600}.empty{padding:30px;color:var(--muted)}
@media(max-width:800px){main{grid-template-columns:1fr;padding:0 18px;gap:14px}#list{max-height:190px}article{padding:22px}header{padding:24px 18px}h1{font-size:24px}}
</style></head><body>
<header><h1>新闻与市场反应</h1><p>1,000 道主选题 · 25 道候补 · 新闻全文与选题依据</p><p>探索材料，独立人工审核尚未完成；本页不含行情答案。所有时间均为北京时间。</p>
<div class="filters"><input id="search" type="search" placeholder="搜索题号、焦点或新闻全文" aria-label="搜索"><select id="set" aria-label="题集"><option value="main">主选题</option><option value="reserve">候补题</option><option value="">全部</option></select><select id="year" aria-label="年份"><option value="">全部年份</option></select><select id="category" aria-label="类别"><option value="">全部类别</option></select></div></header>
<main><nav aria-label="题目列表"><p id="count"></p><div id="list"></div></nav><article id="detail"></article></main>
<script id="dataset" type="application/json">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('dataset').textContent), Q=data.questions, A=data.articles, cats=data.metadata.categories;
const el=id=>document.getElementById(id);let filtered=[], current=null;
function node(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
for(const y of [...new Set(Q.map(q=>q.publication_interval.t_L.slice(0,4)))].sort()){const n=node('option',y);n.value=y;el('year').append(n);}
for(const [k,v] of Object.entries(cats)){const n=node('option',v);n.value=k;el('category').append(n);}
function drawList(){el('count').textContent=`${filtered.length} 道题`;el('list').replaceChildren();for(const q of filtered){const b=node('button',q.question_id+' · '+q.focus.quote.slice(0,85)+(q.focus.quote.length>85?'…':''));b.classList.toggle('active',q.question_id===current);b.onclick=()=>show(q.question_id);el('list').append(b);}}
function sourceText(article,q){const out=node('div',undefined,'source'), chars=Array.from(article.title+'\n'+article.body), spans=[{...q.focus,kind:'focus'},...q.context.map(s=>({...s,kind:'context'}))];const cuts=[...new Set([0,chars.length,...spans.flatMap(s=>[s.start,s.end])])].sort((a,b)=>a-b);for(let i=0;i<cuts.length-1;i++){const start=cuts[i],end=cuts[i+1],text=chars.slice(start,end).join('');const active=spans.filter(s=>s.start<=start&&s.end>=end);if(active.length){const n=node('mark',text,active.some(s=>s.kind==='focus')?'':'context-mark');out.append(n);}else out.append(document.createTextNode(text));}return out;}
function show(id){current=id;const q=Q.find(q=>q.question_id===id);drawList();const root=el('detail');root.replaceChildren();if(!q){root.append(node('p','没有符合条件的题目。','empty'));return;}const a=A[q.article_id],ann=data.annotations[id],pos=filtered.findIndex(x=>x.question_id===id),pager=node('div',undefined,'pager');for(const [label,offset] of [['上一题',-1],['下一题',1]]){const b=node('button',label);b.disabled=pos+offset<0||pos+offset>=filtered.length;b.onclick=()=>show(filtered[pos+offset].question_id);pager.append(b);}root.append(pager,node('div',`${id} · ${q.set==='main'?'主选':'候补'} · ${cats[q.category]}`,'eyebrow'),node('h2',a.title||q.focus.quote),node('div',`来源：${a.source}　首次反应日：${q.reaction_date}`,'meta'),node('div',`发布区间：${q.publication_interval.t_L} — ${q.publication_interval.t_U}`,'meta'),node('h3','事件焦点'),node('div',q.focus.quote,'focus'));
if(q.context.length){root.append(node('h3','同篇上下文'));for(const c of q.context)root.append(node('p',c.quote,'context'));}
root.append(node('h3','选题依据'),node('p',ann.importance_reason));const channel=ann.economic_channel;if(channel?.text)root.append(node('p',channel.text,'context'));
const details=node('details');details.open=true;details.append(node('summary','查看新闻全文'),node('p','黄色为事件焦点，绿色为同事件上下文。','meta'),sourceText(a,q),node('p',`原文编号：${a.article_id}\n原文 SHA256：${a.text_sha256}`,'meta'));root.append(details);const scores=node('details');scores.append(node('summary','辅助评分与材料状态'),node('p','Qwen、DeepSeek、Kimi 的分数用于安排复核顺序，不代替人工判断。'));for(const [key,value]of Object.entries(ann.median_scores)){const names={economic_importance:'经济重大性',a_share_relevance:'A股联系',event_clarity:'事件清晰度',evidence_quality:'证据充分度'};scores.append(node('div',`${names[key]||key}：${value??'缺失'} / 4`));}scores.append(node('p','逐模型理由、引文及已保存的复核证据见 data/annotations 和 data/evidence.jsonl。当前状态：待独立人工审核。','meta'));root.append(scores);history.replaceState(null,'','#'+encodeURIComponent(id));}
function filter(){const needle=el('search').value.trim().toLocaleLowerCase();filtered=Q.filter(q=>(!el('set').value||q.set===el('set').value)&&(!el('year').value||q.publication_interval.t_L.startsWith(el('year').value))&&(!el('category').value||q.category===el('category').value)&&(!needle||(q.question_id+' '+q.focus.quote+' '+A[q.article_id].title+' '+A[q.article_id].body).toLocaleLowerCase().includes(needle)));show(filtered.some(q=>q.question_id===current)?current:filtered[0]?.question_id);}
for(const id of ['search','set','year','category'])el(id).addEventListener('input',filter);const linked=Q.find(q=>q.question_id===decodeURIComponent(location.hash.slice(1)));if(linked){current=linked.question_id;el('set').value=linked.set;}filter();
</script></body></html>'''
