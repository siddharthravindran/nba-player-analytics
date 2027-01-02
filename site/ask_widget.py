"""The floating Ask tab: a small "Ask" button in the bottom-right corner of every page that opens a panel with a
question box and example questions about the page you're on (a player's page asks about him, a team page about them).

    import ask_widget
    text = ask_widget.add(path, text, site_dir)      # from build_awards.finish_page, when ASK_TAB is on

Live for everyone since the soft launch, Dec 21, 2026 (build_awards.ASK_TAB). To turn it off: LIVE = "0" in the Worker's
wrangler.toml and deploy (answers stop at once), or NBN_ASK_TAB=0 for a build without the tab.
On phones the panel opens as a sheet across the bottom of the screen. It remembers whether you left it open.
"""
import html
import json
import re

ENDPOINT = "https://api.nothingbutnumbers.net/api/ask"   # the Cloudflare Worker, on its own subdomain

GENERIC = ["Who's the best player right now?", "Who's winning MVP?", "Best three-point shooters this season",
           "Worst contract in the NBA?"]


def _title(text):
    m = re.search(r"<title>([^<]*)</title>", text)
    return html.unescape(m.group(1)) if m else ""


def suggestions(path, text, team_names):
    """Three or four example questions about what the page shows. team_names: {file name: team name}."""
    name, parent = path.name, path.parent.name
    title = _title(text)
    if parent == "players":
        who = re.split(r" Stats(?:, Contract)? & Ratings", title)[0].strip()
        if who and who != title:
            last = who.split()[-1] if len(who.split()) > 1 else who
            rival = "Luka Dončić" if "Wembanyama" in who else "Victor Wembanyama"
            return [f"Where does {who} rank this season?", f"{who} vs {rival} this season",
                    f"Is {last} on a good contract?", f"{who}'s scoring by season"]
    if parent == "games":
        m = re.match(r"\d{4}-\d{2}-\d{2}-([a-z]+)-([a-z]+)\.html", name)
        if m:
            away, home = m.group(1).upper(), m.group(2).upper()
            return [f"What was the biggest play in {away} at {home}?", f"Who led {home} in scoring?",
                    f"How did this game change {away}'s projection?", "Biggest comeback last night?"]
    if name in team_names:
        t = team_names[name]
        return [f"Will the {t} make the playoffs?", f"Who's the {t}' best player?" if t.endswith("s") else f"Who's {t}'s best player?",
                f"Who's injured on the {t}?", f"How have the {t} done lately?"]
    if parent == "skills":
        skill = title.split(" · ")[0].strip() or "this"
        return [f"Who's the best at {skill.lower()}?", f"Best guards at {skill.lower()}",
                f"Which centers are best at {skill.lower()}?", "Who's the best rim protector?"]
    pages = {
        "index.html": ["Who's winning MVP?", "Who actually deserves MVP?", "Who's the Most Improved favorite?",
                       "Rookie of the Year odds"],
        "standings.html": ["Who's the favorite to win the title?", "Will the Warriors make the playoffs?",
                           "What's the Sixers' projected record?", "Which teams are lucky in close games?"],
        "teams.html": ["Best net rating teams", "Who has the best defense?", "Fastest pace teams"],
        "players.html": ["Who are the top 10 players right now?", "Is Cooper Flagg a top-5 player?",
                         "Who's better, Luka or Giannis?", "Best rebounding point guards"],
        "players-2yr.html": ["Who are the top 10 players right now?", "Biggest scoring jumps from last season"],
        "players-3yr.html": ["Who are the top 10 players right now?", "Biggest scoring jumps from last season"],
        "contracts.html": ["What's the best contract in the league?", "Worst contract in the NBA?",
                           "Which teams have the best contracts?", "Who's winning MVP?"],   # Dec 25: was "Jaden Hardy salary", a test name
        "trade.html": ["Aaron Gordon contract", "Worst contract in the NBA?", "Who has the best contract?"],
        "skills.html": ["Who's the best rim protector?", "Best catch-and-shoot shooters", "Best isolation scorer"],
        "latest-games.html": ["Biggest comeback last night?", "Who had the most points last night?",
                              "What happened in the Blazers game?"],
        "stats.html": ["Best three-point shooters this season", "Best catch-and-shoot shooters", "Best isolation scorer", "Who's the best rim protector?"],
        "lineups.html": ["Best defensive players who aren't centers", "Assists vs turnovers for guards"],
        "compare.html": ["Who's better, Luka or Giannis?", "Curry vs SGA this season"],
        "ball-screens.html": ["Which team defends ball screens best?", "Which teams switch the most?",   # Dec 29: team page, team answers
                              "Which teams play the most drop?"],
        "play-types.html": ["Which team is best in transition?", "Which team defends the pick-and-roll best?",   # Dec 29: team page, team answers
                             "Which team is best in isolation?", "Which teams run the most pick-and-roll?"],
        "shots.html": ["Which teams take the most shots at the rim?", "Which defense allows the lowest FG% at the rim?",   # Dec 29
                       "Which teams take the most corner threes?", "Which teams get the most wide-open shots?"],
    }
    return pages.get(name, GENERIC)


CSS = """
#ask-tab{position:fixed;right:20px;bottom:20px;z-index:40;font-family:Inter,system-ui,sans-serif;--ask:#6EA8FF;--ask2:#A78BFA}
#ask-open{display:flex;align-items:center;gap:9px;background:linear-gradient(135deg,var(--ask),var(--ask2));color:#0B0D12;border:0;
 border-radius:999px;padding:11px 19px 11px 16px;font:700 15px Inter,system-ui,sans-serif;letter-spacing:.01em;cursor:pointer;
 box-shadow:0 8px 28px rgba(110,168,255,.35),0 2px 8px rgba(0,0,0,.5);transition:transform .15s,box-shadow .15s}
#ask-open:hover{transform:translateY(-2px);box-shadow:0 12px 34px rgba(110,168,255,.5),0 2px 8px rgba(0,0,0,.5)}
#ask-open svg{width:21px;height:21px;flex:none}
#ask-open{min-height:56px;padding:0 28px 0 23px;font-size:18px;white-space:nowrap}
#ask-panel{display:none;position:absolute;right:0;bottom:0;width:384px;height:min(560px,80vh);background:#12141A;
 border:1px solid #2E323B;border-radius:16px;box-shadow:0 18px 50px rgba(0,0,0,.6);flex-direction:column;overflow:hidden}
@media (min-width:1100px){#ask-panel{width:452px;height:min(680px,84vh)}}
#ask-panel:before{content:"";position:absolute;left:0;right:0;top:0;height:3px;background:linear-gradient(90deg,var(--ask),var(--ask2))}
#ask-tab.open #ask-panel{display:flex;animation:askup .18s ease-out}
#ask-tab.open #ask-open{display:none}
@keyframes askup{from{opacity:0;transform:translateY(12px) scale(.98)}to{opacity:1;transform:none}}
#ask-head{display:flex;align-items:center;justify-content:space-between;padding:16px 14px 14px 18px;
 background:radial-gradient(120% 140% at 0% 0%,rgba(110,168,255,.16),transparent 60%)}
#ask-head .t{display:flex;align-items:center;gap:10px}
#ask-head .dot{width:30px;height:30px;border-radius:9px;display:grid;place-items:center;background:linear-gradient(135deg,var(--ask),var(--ask2));color:#0B0D12}
#ask-head b{font-size:17px;color:#EEF0F3;display:block;line-height:1.1}
#ask-head small{font-size:11px;color:#8B91A0;letter-spacing:.04em}
#ask-head small i{font-style:normal;color:var(--ask2);text-transform:uppercase;letter-spacing:.08em;margin-left:4px}
#ask-min{background:none;border:0;color:#A3A8B2;font-size:24px;line-height:1;cursor:pointer;padding:4px 9px;border-radius:8px}
#ask-min:hover{background:#23262D;color:#EEF0F3}
#ask-body{padding:6px 18px 14px;overflow-y:auto;flex:1;font-size:14.5px;color:#A3A8B2;line-height:1.5;display:flex;flex-direction:column}
#ask-body .hello{font-size:19px;font-weight:700;color:#EEF0F3;line-height:1.25;margin:6px 0 6px;letter-spacing:-.01em}
#ask-body .hello em{font-style:normal;background:linear-gradient(90deg,var(--ask),var(--ask2));-webkit-background-clip:text;background-clip:text;color:transparent}
#ask-body p{margin:0 0 8px}
#ask-body .asof{display:inline-block;align-self:flex-start;font-size:11.5px;color:#A3A8B2;background:#1A1D24;border:1px solid #2A2E37;border-radius:999px;padding:3px 10px;margin:0 0 14px}
#ask-body .try{font-size:11px;text-transform:uppercase;letter-spacing:.09em;color:#969CA7;margin:0 0 8px}
#ask-ex{display:none;margin:0 0 10px;background:none;border:1px solid #2A2E37;color:#A3A8B2;border-radius:999px;padding:5px 12px;font:inherit;font-size:12.5px;cursor:pointer}
#ask-body.used #ask-ex{display:inline-block}#ask-body.used #ask-intro{display:none}#ask-body.used.ex #ask-intro{display:block}
.ask-chip{display:flex;align-items:center;gap:10px;width:100%;text-align:left;background:#1A1D24;color:#EEF0F3;border:1px solid #2A2E37;
 border-radius:12px;padding:11px 12px;margin:0 0 8px;font:14.5px Inter,system-ui,sans-serif;cursor:pointer;transition:border-color .12s,background .12s,transform .12s}
.ask-chip:hover{border-color:var(--ask);background:#1D2230;transform:translateX(2px)}
.ask-chip .ic{flex:none;width:26px;height:26px;border-radius:8px;display:grid;place-items:center;background:#242936;color:var(--ask);font-size:13px}
.ask-chip .ar{margin-left:auto;color:#5C6270}
.ask-msg{max-width:88%;border-radius:14px;padding:10px 13px;margin:10px 0 0;color:#EEF0F3;white-space:pre-wrap;word-wrap:break-word}
.ask-msg.you{align-self:flex-end;background:linear-gradient(135deg,#2B4C86,#3B3A7A);border-bottom-right-radius:4px}
.ask-msg.bot{align-self:flex-start;background:#1A1D24;border:1px solid #2A2E37;border-bottom-left-radius:4px}
.ask-dots span{display:inline-block;width:6px;height:6px;margin:0 2px;border-radius:50%;background:#969CA7;animation:askb 1s infinite}
.ask-slow{color:#9AA0AB;font-size:13px;margin-left:4px}
.ask-left{margin:10px 0 0;font-size:12px;color:#9AA0AB}
.ask-sk{display:block;min-width:210px}.ask-sk>i{display:block;height:9px;margin-top:9px;border-radius:5px;background:#2B303A;animation:asks 1.2s ease-in-out infinite}
@keyframes asks{50%{opacity:.45}}@media (prefers-reduced-motion:reduce){.ask-sk>i{animation:none}}
.ask-dots span:nth-child(2){animation-delay:.15s}.ask-dots span:nth-child(3){animation-delay:.3s}
@keyframes askb{0%,80%,100%{opacity:.3;transform:none}40%{opacity:1;transform:translateY(-3px)}}
#ask-form{display:flex;align-items:flex-end;gap:8px;margin:0 12px 10px;padding:8px 8px 8px 14px;background:#0C0E12;border:1px solid #2A2E37;border-radius:14px}
#ask-form:focus-within{border-color:var(--ask);box-shadow:0 0 0 3px rgba(110,168,255,.15)}
#ask-q{flex:1;background:transparent;color:#EEF0F3;border:0;resize:none;padding:7px 0;font:15px/1.4 Inter,system-ui,sans-serif;min-width:0;min-height:36px;max-height:140px;overflow-y:auto}
#ask-q:focus{outline:none}
#ask-go{flex:none;width:38px;height:38px;border-radius:10px;border:0;cursor:pointer;display:grid;place-items:center;
 background:linear-gradient(135deg,var(--ask),var(--ask2));color:#0B0D12}
#ask-go:disabled{opacity:.35;cursor:default}
#ask-foot{padding:0 18px 12px;font-size:11.5px;color:#969CA7}
#ask-foot a{color:#A3A8B2}
@media (max-width:600px){
 #ask-tab{right:12px;bottom:12px}
 #ask-open{min-height:48px;padding:0 20px 0 16px;font-size:16px;gap:7px}
 #ask-open svg{width:18px;height:18px}
 #ask-panel{position:fixed;left:0;right:0;bottom:0;width:auto;height:auto;max-height:88vh;max-height:88dvh;border-radius:18px 18px 0 0}
 body{padding-bottom:72px}
 #ask-q{font-size:16px}
}
"""

JS = """
(function(){
  var tab=document.getElementById('ask-tab'); if(!tab) return;
  var q=document.getElementById('ask-q'), go=document.getElementById('ask-go'), body=document.getElementById('ask-body');
  // Measurement (Muse, Dec 20): a random reader ID kept in this browser (no account, no personal data), a random ID
  // per tab, and how each question started. ?nocount marks this browser as the site's own, left out of every count.
  function rid(){ return (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)+Date.now()); }
  var ls={get:function(k){try{return localStorage.getItem(k);}catch(e){return null;}},set:function(k,v){try{localStorage.setItem(k,v);}catch(e){}}};
  if(/[?&]nocount\\b/.test(location.search)) ls.set('nbn_self','1');
  var anon=ls.get('nbn_anon'); if(!anon){ anon=rid(); ls.set('nbn_anon',anon); }
  var sess; try{ sess=sessionStorage.getItem('nbn_sess'); if(!sess){ sess=rid(); sessionStorage.setItem('nbn_sess',sess); } }catch(e){ sess=rid(); }
  var self=ls.get('nbn_self')==='1', prev=null, hist=[], lastSaid='', opened=false, busy=false, loader=null;
  // the chat survives a reload (Muse, Dec 27): this tab's questions on this page, kept in the tab only (sessionStorage,
  // gone when the tab closes, never sent anywhere), redrawn from the spec, so no new model calls
  var CK='nbn_chat:'+location.pathname, restoring=false, restored=false;
  function ss(k,v){ try{ if(v===undefined) return JSON.parse(sessionStorage.getItem(k)||'null'); sessionStorage.setItem(k,JSON.stringify(v)); }catch(e){ return null; } }
  function keep(turn){ if(restoring) return; var a=ss(CK)||[]; a.push(turn); ss(CK,a.slice(-8)); }
  function beacon(type,extra){ try{ var b=JSON.stringify(Object.assign({type:type,anon_id:anon,session_id:sess,self:self,page:location.pathname},extra||{}));
    if(tab.hasAttribute('data-live')) navigator.sendBeacon(tab.getAttribute('data-endpoint')+'/event', new Blob([b],{type:'text/plain'})); }catch(e){} }
  // once a day per browser, on any page: counts readers who come back (Dec 25). The same random ID; nothing else is sent.
  try{ var vday=new Date().toLocaleDateString('en-CA',{timeZone:'America/Los_Angeles'}); if(ls.get('nbn_visit')!==vday){ ls.set('nbn_visit',vday);
    // where this visit came from: the referring site's name only (x.com, google, none), never the full link (Dec 25)
    var rh=''; try{ rh=document.referrer?new URL(document.referrer).hostname.replace(/^www\./,''):''; }catch(e){}
    var ref=!rh?'none':/nothingbutnumbers/.test(rh)?'site':/(^|\.)(t\.co|x\.com|twitter\.com)$/.test(rh)?'x.com':/(^|\.)google\./.test(rh)?'google':rh;
    beacon('visit',{ref:ref}); } }catch(e){}
  function grow(){ if(!q.offsetParent){ go.disabled=!q.value.trim(); return; } q.style.height='auto'; q.style.height=Math.min(q.scrollHeight,140)+'px'; go.disabled=busy||!q.value.trim(); }
  function set(open){ tab.classList.toggle('open',open); document.getElementById('ask-open').setAttribute('aria-expanded',open);
    if(!restoring) ss(CK+':open',!!open);
    if(open&&!restored){ restored=true; restore(); }
    if(open){ grow(); if(!opened){ opened=true; beacon('open'); if(tab.hasAttribute('data-live')) answer().then(function(){ window.NBNAsk.warm&&window.NBNAsk.warm(); }).catch(function(){}); } } if(open&&window.innerWidth>600) setTimeout(function(){q.focus();},50); }
  document.getElementById('ask-open').onclick=function(){set(true);};
  document.getElementById('ask-min').onclick=function(){set(false);};
  document.addEventListener('keydown',function(e){ if(e.key==='Escape'&&tab.classList.contains('open')) set(false); });
  q.addEventListener('input',grow);
  q.addEventListener('keydown',function(e){ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); send('typed'); } });
  document.getElementById('ask-ex').onclick=function(){ body.classList.toggle('ex'); if(body.classList.contains('ex')) body.scrollTop=0; };
  var EX=[];
  tab.querySelectorAll('.ask-chip').forEach(function(b){ var sp=null; try{ sp=JSON.parse(b.getAttribute('data-spec')||'null'); }catch(e){}
    var t=b.getAttribute('data-q'); EX.push({q:t,spec:sp});
    b.onclick=function(){ if(sp){ local(t,sp,'example'); return; } q.value=t; send('example'); }; });
  // question buttons on the page itself (data-ask, optional data-spec): open Ask and ask it (Dec 25, Contracts page)
  document.querySelectorAll('[data-ask]').forEach(function(b){ if(tab.contains(b)) return; var sp=null; try{ sp=JSON.parse(b.getAttribute('data-spec')||'null'); }catch(e){}
    var t=b.getAttribute('data-ask'); b.onclick=function(ev){ ev.preventDefault(); set(true); if(sp){ local(t,sp,'page'); return; } q.value=t; send('page'); }; });
  body.addEventListener('click',function(e){ var a=e.target.closest&&e.target.closest('a'); if(a&&body.contains(a)&&a.closest('.ans')) beacon('source',{href:a.getAttribute('href')}); });
  // question buttons inside an answer (data-ask, optional data-spec), e.g. each team in the every-team play types table (Dec 30)
  body.addEventListener('click',function(e){ var b=e.target.closest&&e.target.closest('[data-ask]'); if(!b||!body.contains(b)||busy) return; e.preventDefault();
    var sp=null; try{ sp=JSON.parse(b.getAttribute('data-spec')||'null'); }catch(x){} var t=b.getAttribute('data-ask');
    if(sp){ local(t,sp,'answer'); return; } q.value=t; send('answer'); });
  function say(text,cls){ var d=document.createElement('div'); d.className='ask-msg '+cls; d.textContent=text;
    body.appendChild(d); return d; }
  function show(d){ var top=d.offsetTop-body.offsetTop-8, fit=d.offsetHeight+16<=body.clientHeight;   // the chat scrolls, never the page
    body.scrollTop=Math.max(0, fit ? top+d.offsetHeight+16-body.clientHeight : top); }   // all of it if it fits (follow-up buttons too), else its top
  // share an answer (Muse Rockets, Dec 29: no way to copy or share one): a link that asks the same question on this page
  function shareBtn(d,t){ try{ var u=location.origin+location.pathname+'?ask='+encodeURIComponent(t).replace(/%20/g,'+');
    var b=document.createElement('button'); b.type='button'; b.className='ask-share'; b.textContent='\u2197 Share this answer';
    b.onclick=function(){ beacon('share',{}); var ok=function(){ b.textContent='Link copied'; setTimeout(function(){ b.textContent='\u2197 Share this answer'; },1800); };
      if(navigator.share&&/Mobi|Android|iPhone|iPad/i.test(navigator.userAgent)){ navigator.share({title:t,url:u}).catch(function(){}); return; }
      if(navigator.clipboard&&navigator.clipboard.writeText) navigator.clipboard.writeText(u).then(ok,function(){ prompt('Copy this link:',u); });
      else prompt('Copy this link:',u); };
    d.appendChild(b); }catch(e){} }
  // a button is a plain question (sent to the Worker) or carries its own spec (drawn here: instant, free, no Claude)
  function chips(d,list,entry,wrap){ if(!list||!list.length) return; var w=document.createElement('div'); w.className='ask-follow';
    list.forEach(function(x){ var label=typeof x==='string'?x:x.q, spec=typeof x==='string'?null:x.spec;
      var b=document.createElement('button'); b.type='button'; b.textContent=label;
      b.onclick=function(){ if(spec){ local(label,spec,entry); return; } q.value=wrap?wrap(label):label; send(entry); }; w.appendChild(b); }); d.appendChild(w); }
  function answer(){ if(!loader) loader=new Promise(function(ok,no){ var s=document.createElement('script'); s.src='/ask/answer.js'; s.onload=ok; s.onerror=no; document.head.appendChild(s); }); return loader; }
  var EP=tab.getAttribute('data-endpoint');
  // the free log of an answer drawn here (fast path) or a timeout: fired after the answer shows, never in its way
  function logLocal(t,spec,entry,ms,verdict){ try{ if(!tab.hasAttribute('data-live')) return;
    var b=JSON.stringify({question:t,spec:spec,entry:entry,ms:ms,verdict:verdict||'local',text:verdict?'':lastSaid,anon_id:anon,session_id:sess,self:self,page:location.pathname});
    navigator.sendBeacon(EP+'/local', new Blob([b],{type:'text/plain'})); }catch(e){} }
  function start(t){ q.value=''; busy=true; grow(); body.classList.add('used'); body.classList.remove('ex'); say(t,'you');
    var wait=say('','bot'); wait.innerHTML='<span class="ask-dots"><span></span><span></span><span></span></span>'; if(!pin) body.scrollTop=body.scrollHeight; return wait; }
  // a two-part question (Muse Rockets, Dec 29): the second part's wait and answer kept the first answer scrolled away.
  // pin = the first answer; while it's set, nothing jumps to the bottom, and the second answer leaves the first in view
  var chained=false, pin=null, pre=null;
  function done(){ busy=false; grow(); if(pin&&!chained) pin=null; }
  function draw(wait,t,spec,through,choices){
    return answer().then(function(){ return window.NBNAsk.render(spec,{through:through,question:t}); }).then(function(r){
      wait.className='ask-msg bot ans'; wait.innerHTML=r.html; keep({t:t,spec:spec,through:through||null,choices:choices||null});
      chips(wait,choices||[],'clarify'); chips(wait,r.options,'clarify',function(x){ return t+' (I mean '+x+')'; }); chips(wait,r.follow,'follow'); shareBtn(wait,t);
      if(prev&&prev.question){ hist.push(String(prev.question).slice(0,200)); hist=hist.slice(-3); } prev={question:t,spec:spec,earlier:hist.slice()};
      if(pin&&pin!==wait&&pin.isConnected){ var pq=pin.previousElementSibling||pin; body.scrollTop=Math.max(0,pq.offsetTop-body.offsetTop-8); pin=null; } else show(wait); done();
      // what the answer said, for the owner's log (Dec 24): the text only, capped, no personal data
      try{ var vp=wait.querySelector('.ask-verdict'), said=((vp?vp.innerText:wait.innerText)||'').replace(/\s+/g,' ').trim().slice(0,1200);
        lastSaid=said;     // a local answer sends it with its log row; a model answer's row is already logged, so send it now (Dec 27: share-link visitors left before a 1.5s beacon)
        if(said&&through&&!restoring) beacon('answer',{question:t,text:said}); }catch(e){}
      // a two-part question: the second part is asked next, by itself (once; its own answer can't chain another)
      if(spec&&spec.second&&!chained&&!restoring){ chained=true; pin=wait; setTimeout(function(){ q.value=spec.second; send('second'); },350); } else { chained=false; pin=null; } });
  }
  function local(t,spec,entry,choices){
    if(busy) return; if(entry!=='second') pin=null; var wait=start(t), t0=performance.now();
    draw(wait,t,spec,null,choices).then(function(){ logLocal(t,spec,entry,Math.round(performance.now()-t0)); })
      .catch(function(){ wait.textContent="Something went wrong drawing that. Try asking another way."; show(wait); done(); });
  }
  function send(entry){
    var t=q.value.trim(); if(!t||busy) return; if(entry!=='second') pin=null;
    if(!tab.hasAttribute('data-live')){ var w0=start(t); setTimeout(function(){ w0.textContent="Ask isn't open yet. It's coming soon: answers from this site's data, with the date and a link to the page."; show(w0); done(); },600); return; }
    // a bare player name is answered here: one match -> his card, several -> "which one?" (never picked silently).
    // So are the commonest whole questions (NBNAsk.route): two players compared, an award race, a team or player's last N games
    if(entry==='typed'||entry==='link'||entry==='hero'){ busy=true; answer().then(function(){ return window.NBNAsk.byName(t).then(function(m){ return m||window.NBNAsk.route(t); }); }).catch(function(){ return null; }).then(function(m){
      busy=false; if(m) local(t,m.spec,'name',m.choices); else model(t,entry); }); return; }
    model(t,entry);
  }
  function model(t,entry){
    var wait=start(t), t0=performance.now(), ctl=window.AbortController?new AbortController():null, over=false;
    // never silent: a note at 3 seconds, and an honest stop at 12 with examples that answer instantly
    // the shape of an answer straight away, so a slow one doesn't look stuck
    wait.innerHTML='<span class="ask-sk" role="status"><span class="ask-slow" style="margin:0">Looking it up…</span><i style="width:92%"></i><i style="width:74%"></i><i style="width:58%"></i></span>'; if(!pin) body.scrollTop=body.scrollHeight;
    // name what it's looking up, when the question says (Dec 25): a wait feels shorter when you can see it's on your question
    try{ if(window.NBNAsk&&window.NBNAsk.hint) window.NBNAsk.hint(t).then(function(h){ var s=wait.querySelector('.ask-sk .ask-slow'); if(h&&s&&s.textContent==='Looking it up\u2026') s.textContent=h; }).catch(function(){}); }catch(e){}
    var slow=setTimeout(function(){ var s=wait.querySelector('.ask-sk .ask-slow'); if(s) s.textContent="Writing it up from our numbers, a few more seconds…"; },3000);
    var stop=setTimeout(function(){ over=true; if(ctl) ctl.abort(); clearTimeout(slow);
      wait.textContent="That took too long, sorry. Try one of these:"; chips(wait,EX,'example'); show(wait); done();
      logLocal(t,null,entry,Math.round(performance.now()-t0),'timeout'); },12000);
    answer();
    // a two-part question's second part was sent as soon as the first part's spec came back (Muse Rockets, Dec 29:
    // the two ran one after the other); use that reply instead of asking again
    var mine=entry==='second'&&pre&&pre.q===t?pre.p:null; if(entry==='second') pre=null;
    (mine||fetch(EP,{method:'POST',headers:{'Content-Type':'application/json'},signal:ctl?ctl.signal:undefined,
      body:JSON.stringify({question:t,page:location.pathname,previous:prev,anon_id:anon,session_id:sess,entry:entry||'typed',self:self})})
      .then(function(r){return r.json();}))
      .then(function(a){ if(over) return; clearTimeout(slow); clearTimeout(stop);
        if(a&&a.spec&&a.spec.second&&entry!=='second'&&!restoring){ var sq=a.spec.second;
          pre={q:sq,p:fetch(EP,{method:'POST',headers:{'Content-Type':'application/json'},
            body:JSON.stringify({question:sq,page:location.pathname,previous:{question:t,spec:a.spec,earlier:(prev&&prev.question?hist.concat([String(prev.question).slice(0,200)]):hist).slice(-3)},anon_id:anon,session_id:sess,entry:'second',self:self})})
            .then(function(r){return r.json();})}; pre.p.catch(function(){ pre=null; }); }
        if(!a.spec){ wait.textContent=a.text||a.detail||"I couldn't answer that. Try asking another way."; if(a.text) keep({t:t,text:a.text}); if(a.why==='day'||a.error==='budget') chips(wait,EX,'example'); show(wait); done(); return; }
        return draw(wait,t,a.spec,a.through).then(function(){
          if(a.left!=null&&a.left<=5){ var n=document.createElement('p'); n.className='ask-left'; n.textContent=(a.left?a.left+' typed question'+(a.left===1?'':'s')+' left today.':"That was today's last typed question.")+' Example questions don\u2019t count.'; wait.appendChild(n); show(wait); }
          beacon('shown',{ms:Math.round(performance.now()-t0),entry:entry||'typed',cached:!!a.cached}); });
      })
      .catch(function(){ if(over) return; clearTimeout(slow); clearTimeout(stop); wait.textContent="Ask couldn't be reached. Try again in a minute."; show(wait); done(); });
  }
  function restore(){ var turns=ss(CK)||[]; if(!turns.length||!tab.hasAttribute('data-live')) return;
    body.classList.add('used'); body.classList.remove('ex');
    var slots=turns.map(function(x){ var you=say(x.t,'you'), w=say('','bot'); w.innerHTML='<span class="ask-dots"><span></span><span></span><span></span></span>'; return {x:x,you:you,w:w}; });
    restoring=true; busy=true; grow();
    // an answer kept from before the nightly redraws with today's numbers, so say so (Muse, Dec 29: restored answers
    // "changed" after a reload)
    var now=fetch('/ask/manifest.json',{cache:'no-cache'}).then(function(r){ return r.json(); }).then(function(m){ return m.through||null; }).catch(function(){ return null; });
    var md=function(d){ var x=String(d||'').split('-'); return x.length===3?['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][+x[1]-1]+' '+(+x[2]):d; };
    slots.reduce(function(p,s){ return p.then(function(){
      if(s.x.text){ s.w.textContent=s.x.text; return; }
      return draw(s.w,s.x.t,s.x.spec,s.x.through,s.x.choices).then(function(){ return now.then(function(cur){
          if(cur&&s.x.through&&cur!==s.x.through){ var n=document.createElement('p'); n.className='ask-sub'; n.style.margin='0 0 8px';
            n.textContent='Updated with the latest numbers (games through '+md(cur)+'); this was first answered with games through '+md(s.x.through)+'.'; s.w.insertBefore(n,s.w.firstChild); } }); })
        .catch(function(){ s.you.remove(); s.w.remove(); }); }); }, Promise.resolve())
      .then(function(){ restoring=false; busy=false; grow(); var last=slots[slots.length-1]; if(last&&last.w.isConnected) show(last.w); else body.scrollTop=body.scrollHeight; });
  }
  document.getElementById('ask-form').onsubmit=function(e){ e.preventDefault(); send('typed'); };
  // the home page's Ask box (Jan 2, 2027) asks through here: a spec is drawn here, free; typed text is routed like the panel's
  window.NBNAskUI={ask:function(t,sp,entry){ t=String(t||'').trim(); if(!t) return; set(true); if(sp){ local(t,sp,entry||'hero'); return; } q.value=t; send(entry||'hero'); }};
  document.dispatchEvent(new Event('nbn-ask-ready'));
  grow();
  if(ss(CK+':open')&&(ss(CK)||[]).length) set(true);
  // a shared link that asks a question for you: nothingbutnumbers.net/?ask=Are+the+Knicks+still+a+playoff+team (Dec 24).
  // The address is cleaned right away so a reload doesn't ask again; the same first question the same day is free (cache).
  try{ var sq=new URLSearchParams(location.search).get('ask');
    if(sq&&tab.hasAttribute('data-live')){ sq=sq.trim().slice(0,200);
      if(history.replaceState){ var u=new URL(location.href); u.searchParams.delete('ask'); history.replaceState(null,'',u.pathname+(u.search||'')+u.hash); }
      if(sq) setTimeout(function(){ set(true); q.value=sq; send('link'); },400); } }catch(e){}
})();
"""

ICONS = [("rank", "#"), ("odds", "%"), ("contract", "$"), ("salary", "$"), ("injur", "+"), ("tall", "↕"), ("college", "★"),
         ("pick", "★"), ("vs", "⇄"), ("better", "⇄"), ("by season", "↗"), ("jump", "↗"), ("playoffs", "%"), ("title", "%"),
         ("mvp", "★"), ("deserve", "★"), ("record", "%"), ("play", "▶"), ("game", "▶"), ("comeback", "▶"), ("last night", "▶")]


HOME_BOX = [True]   # the home page's Ask box (off: the old button row)
CODES = {}      # team page file -> team code, set by build_awards.finish_page

_POS = {"guards": ["PG", "SG"], "centers": ["C"], "point guards": ["PG"], "forwards": ["SF", "PF"]}
_STATIC = {
    "Who's winning MVP?": {"fact": "awards", "award": "MVP"},
    "Who actually deserves MVP?": {"fact": "deserving", "award": "MVP"},
    "Who's the Most Improved favorite?": {"fact": "awards", "award": "Most Improved"},
    "Rookie of the Year odds": {"fact": "awards", "award": "Rookie of the Year"},
    "Who's the favorite to win the title?": {"fact": "standings"},
    "Who are the top 10 players right now?": {"fact": "players", "top_n": 10},
    "Who's the best player right now?": {"fact": "players", "top_n": 10},
    "Is Cooper Flagg a top-5 player?": {"fact": "players", "players": ["Cooper Flagg"]},
    "Who's better, Luka or Giannis?": {"fact": "players", "players": ["Luka Dončić", "Giannis Antetokounmpo"]},
    "Curry vs SGA this season": {"fact": "players", "players": ["Stephen Curry", "Shai Gilgeous-Alexander"]},
    "Best rebounding point guards": {"chart": "player_bar", "stat": "REB", "positions": ["PG"], "filters": [{"column": "GP", "op": ">=", "value": 10}]},
    "Best three-point shooters this season": {"chart": "player_bar", "stat": "FG3_PCT", "filters": [{"column": "GP", "op": ">=", "value": 10}, {"column": "FG3A", "op": ">=", "value": 4}]},
    "Which centers shoot the most threes?": {"chart": "player_bar", "stat": "FG3A", "positions": ["C"], "filters": [{"column": "GP", "op": ">=", "value": 10}]},
    "What's the best contract in the league?": {"fact": "contracts", "top_n": 10},
    "Who has the best contract?": {"fact": "contracts", "top_n": 10},
    "Worst contract in the NBA?": {"fact": "contracts", "direction": "bottom", "top_n": 10},
    "Which teams have the best contracts?": {"fact": "contracts", "top_n": 10},
    "Aaron Gordon contract": {"fact": "contracts", "players": ["Aaron Gordon"]},
    "Best net rating teams": {"chart": "team_bar", "stat": "NET_RATING"},
    "Who has the best defense?": {"chart": "team_bar", "stat": "DEF_RATING"},
    "Fastest pace teams": {"chart": "team_bar", "stat": "PACE"},
    "Biggest comeback last night?": {"fact": "stories"},
    "Who had the most points last night?": {"fact": "games"},
    "Will the Warriors make the playoffs?": {"fact": "standings", "teams": ["GSW"]},
    "What's the Sixers' projected record?": {"fact": "standings", "teams": ["PHI"]},
    "Best catch-and-shoot shooters": {"chart": "player_bar", "stat": "SKILL_CATCH_AND_SHOOT"},
    "Best isolation scorer": {"chart": "player_bar", "stat": "SKILL_ISOLATION"},
    "Who's the best in transition?": {"chart": "player_bar", "stat": "SKILL_TRANSITION"},
    "Best pick-and-roll ball handlers": {"chart": "player_bar", "stat": "SKILL_PICK_AND_ROLL"},
    "Best post-up scorers": {"chart": "player_bar", "stat": "SKILL_POST_UPS"},
    "Which team is best in transition?": {"chart": "team_bar", "stat": "PT_TRANSITION_PPP"},
    "Which team defends the pick-and-roll best?": {"chart": "team_bar", "stat": "OPP_PT_PNR_HANDLER_PPP"},
    "Which team is best in isolation?": {"chart": "team_bar", "stat": "PT_ISOLATION_PPP"},
    "Which teams run the most pick-and-roll?": {"chart": "team_bar", "stat": "PT_PNR_HANDLER_POSS_PCT"},
    "Which team defends ball screens best?": {"chart": "team_bar", "stat": "OPP_BS_PPP"},
    "Which teams switch the most?": {"chart": "team_bar", "stat": "BS_SWITCH_PCT"},
    "Which teams play the most drop?": {"chart": "team_bar", "stat": "BS_DROP_PCT"},
    "Which teams take the most shots at the rim?": {"chart": "team_bar", "stat": "SHOT_RIM_SHARE"},
    "Which defense allows the lowest FG% at the rim?": {"chart": "team_bar", "stat": "OPP_SHOT_RIM_FG_PCT"},
    "Which teams take the most corner threes?": {"chart": "team_bar", "stat": "SHOT_CORNER3_SHARE"},
    "Which teams get the most wide-open shots?": {"chart": "team_bar", "stat": "SHOT_WIDE_OPEN_SHARE"},
    "Who deserves to be an All-Star?": {"fact": "deserving", "award": "All-Star"},
    "Biggest scoring jumps from last season": {"chart": "player_season_change", "stat": "PTS", "filters": [{"column": "GP", "op": ">=", "value": 10}]},
}


def example_spec(q, path, team_names, who=None, rival=None, skill_col=None):
    """The spec for an example question, when its intent is known; None sends it to Claude like a typed one.
    Checked against the manifest by check_examples() before a build ships them."""
    if q in _STATIC:
        return dict(_STATIC[q])
    if who:
        if q.startswith("Where does "):
            return {"fact": "players", "players": [who]}
        if " vs " in q:
            return {"fact": "players", "players": [who, rival]}
        if q.startswith("Is ") and "contract" in q:
            return {"fact": "contracts", "players": [who]}
        if q.endswith("scoring by season"):
            return {"chart": "player_trend_seasons", "stat": "PTS", "players": [who]}
    code = CODES.get(path.name)
    if code and path.name in team_names:
        if "playoffs" in q:
            return {"fact": "standings", "teams": [code]}
        if "best player" in q:
            return {"fact": "players", "teams": [code], "top_n": 5}
        if q.endswith("done lately?"):
            return {"fact": "recent", "teams": [code], "last_n": 10}
        if "injured" in q:
            return {"fact": "injuries", "teams": [code]}
        if "contract" in q:
            return {"fact": "contracts", "teams": [code], "top_n": 5}
    if skill_col:
        if q.startswith("Best guards"):
            return {"chart": "player_bar", "stat": skill_col, "positions": ["PG", "SG"]}
        if q.startswith("Which centers"):
            return {"chart": "player_bar", "stat": skill_col, "positions": ["C"]}
        if q.startswith("Who's the best at"):
            return {"chart": "player_bar", "stat": skill_col}
    if q == "Who's the best rim protector?":
        return {"chart": "player_bar", "stat": "SKILL_RIM_PROTECTION"}
    return None


def _full(spec):
    out = {"chart": "fact", "stat": None, "stat_y": None, "season": None, "season_from": None, "season_type": "Regular Season",
           "players": [], "teams": [], "positions": [], "filters": [], "top_n": 10, "direction": "top", "fact": None, "award": None,
           "options": [], "reason": None, "title": "", "explanation": "", "substitute": False, "last_n": None, "last_days": None, "leave_out": []}
    out.update(spec)
    if out["chart"] != "fact":
        out["fact"] = None
    return out


def _icon(q):
    low = q.lower()
    return next((ic for k, ic in ICONS if k in low), "▮")


def widget(questions, bottom=20, live=False, through=None, specs=None):
    specs = specs or [None] * len(questions)
    sp = lambda x: f' data-spec="{html.escape(json.dumps(_full(x), ensure_ascii=False))}"' if x else ""
    chips = "".join(f'<button type="button" class="ask-chip" data-q="{html.escape(x)}"{sp(y)}><span class="ic">{_icon(x)}</span>'
                    f'<span>{html.escape(x)}</span><span class="ar">&#8594;</span></button>' for x, y in zip(questions, specs))
    style = f' style="bottom:{bottom}px"' if bottom != 20 else ""
    bubble = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linejoin="round" aria-hidden="true">'
              '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>')
    return (f'<div id="ask-tab" data-endpoint="{ENDPOINT}"{" data-live" if live else ""}{style}>'
            f'<button id="ask-open" type="button" aria-expanded="false" aria-controls="ask-panel" aria-label="Ask a question">{bubble}Ask</button>'
            f'<div id="ask-panel" role="dialog" aria-label="Ask about the NBA">'
            f'<div id="ask-head"><div class="t"><span class="dot">{bubble.replace("<svg ", "<svg width=16 height=16 ")}</span>'
            f'<div><b>Nothing But Numbers</b><small>Ask<i>beta</i></small></div></div>'
            f'<button id="ask-min" type="button" aria-label="Minimize">&#8211;</button></div>'
            f'<div id="ask-body"><div id="ask-intro"><div class="hello">Ask the <em>numbers</em>.</div>'
            f'<p>Players, teams, contracts, award races, injuries and games. Player and team stats go back to 2015-16.</p>'
            f'{f"<div class=asof>Games through {html.escape(through)}</div>" if through else ""}'
            f'<div class="try">Try one</div>{chips}</div>'
            f'<button id="ask-ex" type="button">Example questions</button></div>'
            f'<form id="ask-form"><textarea id="ask-q" rows="1" maxlength="300" placeholder="Ask a question…"></textarea>'
            f'<button id="ask-go" type="submit" aria-label="Send"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg></button></form>'
            f'<div id="ask-foot">Just our numbers: no news or rumors. <a href="/method.html#m-ask">How it works</a></div>'
            f'</div></div>')


# The home page's Ask box (Jan 2, 2027, from the PointForward comparison: their Ask is the front door, ours was a tab in
# the corner). A real question box on the phone's first screen, and one example answer under it that cycles through
# these. Curated only, never visitors' questions. Each carries its own spec, so a tap is drawn on the page: free.
HERO = [("What's the worst contract in the NBA?", {"fact": "contracts", "direction": "bottom"}),
        ("What would it take for Luka Dončić to win MVP?", {"fact": "awards", "award": "MVP", "players": ["Luka Dončić"]}),
        ("Who's overpaid on the Lakers?", {"fact": "contracts", "teams": ["LAL"], "direction": "bottom", "top_n": 5}),
        ("Who's the best bargain in the NBA?", {"fact": "contracts"}),
        ("Are defenders underpaid?", {"fact": "market"})]
HERO_CSS = """<style>
#askhero{margin:14px 0 4px;padding:14px;border:1px solid rgba(110,168,255,.35);border-radius:14px;
 background:linear-gradient(180deg,rgba(110,168,255,.10),rgba(167,139,250,.05));font-family:Inter,system-ui,sans-serif}
#askhero .askh-l{display:block;font-weight:700;font-size:17px;color:#EEF0F3;margin:0 0 8px;letter-spacing:-.01em}
#askhero .askh-l em{font-style:normal;color:#6EA8FF}
#askhero .askh-row{display:flex;gap:8px}
#askhero input{flex:1;min-width:0;font:16px Inter,system-ui,sans-serif;color:#EEF0F3;background:#0B0D12;border:1px solid #2E323B;
 border-radius:10px;padding:11px 12px;-webkit-appearance:none;appearance:none}
#askhero input:focus{outline:2px solid #6EA8FF;outline-offset:1px;border-color:transparent}
#askhero input::placeholder{color:#7A808C}
#askhero .askh-go{flex:none;font:700 16px Inter,system-ui,sans-serif;color:#0B0D12;border:0;border-radius:10px;padding:0 15px;cursor:pointer;
 background:linear-gradient(135deg,#6EA8FF,#A78BFA)}
#askhero .askh-ex{display:block;width:100%;text-align:left;margin:10px 0 0;padding:10px 12px;border:1px solid #2E323B;border-radius:10px;
 background:#12141A;color:#EEF0F3;font:inherit;cursor:pointer;height:108px;overflow:hidden;transition:opacity .25s}
#askhero .askh-ex.fade{opacity:0}
#askhero .askh-ex:hover{border-color:rgba(110,168,255,.55)}
#askhero .askh-q{display:block;font-weight:600;font-size:14px;line-height:1.35;color:#EEF0F3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#askhero .askh-a{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;font-size:13.5px;line-height:1.4;color:#B4B9C3;margin:4px 0 0;height:38px}
#askhero .askh-more{display:block;font-size:12.5px;color:#6EA8FF;margin:5px 0 0}
#askhero .askh-foot{display:flex;justify-content:space-between;align-items:center;gap:8px;margin:8px 0 0;font-size:12px;color:#969CA7}
#askhero .askh-dots{display:flex;gap:2px}
#askhero .askh-dots button{width:24px;height:24px;border:0;background:none;padding:0;cursor:pointer;display:grid;place-items:center}
#askhero .askh-dots button::after{content:"";width:6px;height:6px;border-radius:50%;background:#3A3F4A}
#askhero .askh-dots button[aria-current=true]::after{background:#6EA8FF}
@media (max-width:600px){#askhero{margin:10px 0 2px;padding:12px}#askhero .askh-l{font-size:16px}}
</style>"""
HERO_JS = r"""<script>
(function(){ var box=document.getElementById('askhero'); if(!box) return;
  var X=[]; try{ X=JSON.parse(document.getElementById('askh-data').textContent); }catch(e){}
  var f=box.querySelector('form'), inp=box.querySelector('input'), ex=box.querySelector('.askh-ex'), dots=box.querySelectorAll('.askh-dots button');
  var i=0, held=false, tm=null, still=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;
  function ask(t,sp){ if(window.NBNAskUI){ window.NBNAskUI.ask(t,sp,'hero'); return true; } return false; }
  function show(n){ i=(n+X.length)%X.length; var x=X[i];
    ex.querySelector('.askh-q').textContent=x.q; var a=ex.querySelector('.askh-a'); a.textContent=x.a||''; a.style.visibility=x.a?'':'hidden';
    ex.setAttribute('aria-label','Ask: '+x.q); dots.forEach(function(d,k){ d.setAttribute('aria-current',k===i?'true':'false'); }); }
  function next(){ if(held||document.hidden) return; ex.classList.add('fade'); setTimeout(function(){ show(i+1); ex.classList.remove('fade'); },250); }
  function hold(){ held=true; if(tm){ clearInterval(tm); tm=null; } }
  box.addEventListener('pointerdown',hold); box.addEventListener('focusin',hold); box.addEventListener('mouseenter',hold);
  box.addEventListener('mouseleave',function(){ if(document.activeElement!==inp&&!still&&!tm){ held=false; tm=setInterval(next,5500); } });
  dots.forEach(function(d,k){ d.onclick=function(e){ e.preventDefault(); hold(); show(k); }; });
  ex.onclick=function(){ hold(); var x=X[i]; if(!ask(x.q,x.spec)) location.href='/?ask='+encodeURIComponent(x.q); };
  f.onsubmit=function(e){ e.preventDefault(); var t=inp.value.trim(); if(!t) { inp.focus(); return; }
    if(ask(t,null)){ inp.value=''; inp.blur(); } else location.href='/?ask='+encodeURIComponent(t); };
  if(X.length){ show(0); if(!still) tm=setInterval(next,5500); }
})();
</script>"""
_HERO_CACHE = {}


def hero_examples(site_dir=None):
    """[{q, spec, a}]: each example with its answer's first sentence, drawn by site/ask_preview.js from tonight's ask/ data.
    If node or a file fails, the question still shows with no answer line (a tap still answers it)."""
    import os
    import subprocess
    from pathlib import Path
    key = str(site_dir)
    if key in _HERO_CACHE:
        return _HERO_CACHE[key]
    xs = [{"q": q, "spec": _full(sp)} for q, sp in HERO]
    here = site_dir and (Path(site_dir) / "ask" / "f" / "contracts.json").exists()   # a preview folder has no data: the live site's
    env = dict(os.environ, **({"NBN_SITE": str(site_dir)} if here else {}))
    try:
        r = subprocess.run(["node", str(Path(__file__).with_name("ask_preview.js")), json.dumps(xs, ensure_ascii=False)],
                           capture_output=True, text=True, timeout=60, env=env)
        got = {x["q"]: x["a"] for x in json.loads(r.stdout or "[]")}
    except Exception as ex:
        print(f"⚠️ home Ask box: no example answers ({type(ex).__name__}: {ex})")
        got = {}
    out = [dict(x, a=got.get(x["q"], "")) for x in xs]
    _HERO_CACHE[key] = out
    return out


def hero(site_dir=None):
    """The home page's Ask box: question box, one cycling example answer, its data and script."""
    xs = hero_examples(site_dir)
    x0 = xs[0]
    data = json.dumps(xs, ensure_ascii=False).replace("</", "<\\/")
    dots = "".join(f'<button type="button" aria-label="Example {k + 1}"{" aria-current=true" if not k else ""}></button>' for k in range(len(xs)))
    return (HERO_CSS + '<section id="askhero" aria-label="Ask the numbers">'
            '<form role="search" action="/" method="get"><label class="askh-l" for="askh-q">Ask the <em>numbers</em></label>'
            '<div class="askh-row"><input id="askh-q" name="ask" type="search" enterkeyhint="go" maxlength="300" autocomplete="off" '
            'placeholder="Player, team or contract"><button class="askh-go" type="submit">Ask</button></div></form>'
            f'<button type="button" class="askh-ex" aria-label="Ask: {html.escape(x0["q"])}"><span class="askh-q">{html.escape(x0["q"])}</span>'
            f'<span class="askh-a">{html.escape(x0["a"])}</span><span class="askh-more">See the full answer →</span></button>'
            f'<div class="askh-foot"><span>Free, from our numbers. No news or rumors.</span><span class="askh-dots">{dots}</span></div>'
            f'<script type="application/json" id="askh-data">{data}</script></section>' + HERO_JS)


def add_hero(path, text, site_dir=None):
    """The Ask box right after the home page's headline and its sub line (where the button row goes on other pages)."""
    m = re.search(r"<h1[^>]*>.*?</h1>\s*<p[^>]*>.*?</p>", text, re.S)
    if not m or 'id="askhero"' in text:
        return text
    return text[:m.end()] + "\n" + hero(site_dir) + text[m.end():]


def inline_questions(path, team_names):
    """[(button label, question)] for a row of buttons under the page's headline (Dec 28: Ask went quiet once visitors
    stopped landing on Contracts, the one page that had them). Only ones answered on the page, so the row never spends
    the Claude budget. Labels are short so the row fits in two lines on a phone; the answer repeats the full question."""
    if path.name == "index.html" and path.parent.name != "players":
        return [("Who deserves MVP?", "Who actually deserves MVP?"), ("Deserving All-Stars", "Who deserves to be an All-Star?"),
                ("MVP odds", "Who's winning MVP?")]
    if path.name == "play-types.html":
        return [("Best in transition?", "Which team is best in transition?"), ("Best P&R defense?", "Which team defends the pick-and-roll best?"),
                ("Best isolation team?", "Which team is best in isolation?")]
    if path.name in team_names:
        t = team_names[path.name]
        return [("Playoff chances?", f"Will the {t} make the playoffs?"),
                ("Best player?", f"Who's the {t}' best player?" if t.endswith("s") else f"Who's {t}'s best player?"),
                ("Best contracts?", f"Best contracts on the {t}")]
    return []


def inline_row(path, text, team_names):
    """The button row, put right after the headline's sub line; text unchanged if the page has no such spot."""
    qs = [(lab, q, example_spec(q, path, team_names)) for lab, q in inline_questions(path, team_names)]
    qs = [x for x in qs if x[2]]
    m = re.search(r"<h1[^>]*>.*?</h1>\s*<p[^>]*>.*?</p>", text, re.S)
    if not qs or not m or "data-ask=" in text[:m.end() + 2000]:
        return text
    row = ('<p class="sub ask-row" style="margin: 0; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: 13px">'
           '<span style="color: #A3A8B2">Ask:</span>'
           + "".join(f'<button type="button" data-ask="{html.escape(q)}" data-spec="{html.escape(json.dumps(_full(sp), ensure_ascii=False))}" '
                     'style="font: inherit; font-size: 13px; color: #EEF0F3; background: rgba(110,168,255,0.12); border: 1px solid '
                     'rgba(110,168,255,0.35); border-radius: 999px; padding: 4px 10px; cursor: pointer; white-space: nowrap">'
                     f'{html.escape(lab)}</button>' for lab, q, sp in qs) + "</p>")
    return text[:m.end()] + "\n" + row + text[m.end():]


def add(path, text, team_names, live=False, external=False):
    """The tab, its style and script, added before </body> (once)."""
    if 'id="ask-tab"' in text or "</body>" not in text:
        return text
    if path.name == "index.html" and path.parent.name != "players" and HOME_BOX[0]:
        text = add_hero(path, text, path.parent)       # the home page: the Ask box in place of the button row
    else:
        text = inline_row(path, text, team_names)
    bottom = 88 if path.name == "trade.html" else 20          # above the trade machine's sticky verdict bar
    m = re.search(r"games through ([A-Z][a-z]{2} \d{1,2})", text, re.I)    # the page's own date, so the two never disagree
    qs = suggestions(path, text, team_names)
    who = rival = skill_col = None
    if path.parent.name == "players":
        title = _title(text)
        who = re.split(r" Stats(?:, Contract)? & Ratings", title)[0].strip()
        who = who if who != title else None
        rival = "Luka Dončić" if who and "Wembanyama" in who else "Victor Wembanyama"
    if path.parent.name == "skills":
        skill_col = "SKILL_" + path.stem.upper().replace("-", "_")
    specs = [example_spec(x, path, team_names, who, rival, skill_col) for x in qs]
    if external:                  # /ask/widget.css and /ask/widget.js where the inline copies were (build_awards.write_static)
        block = (f'<link rel="stylesheet" href="/ask/widget.css">\n{widget(qs, bottom, live, m.group(1) if m else None, specs)}'
                 f'\n<script src="/ask/widget.js"></script>\n')     # same spot as the inline style was: same cascade order
    else:
        block = f"<style>{CSS}</style>\n{widget(qs, bottom, live, m.group(1) if m else None, specs)}\n<script>{JS}</script>\n"
    return text.replace("</body>", block + "</body>", 1)
