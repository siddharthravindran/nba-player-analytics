"""The floating Ask tab: a small "Ask" button in the bottom-right corner of every page that opens a panel with a
question box and example questions about the page you're on (a player's page asks about him, a team page about them).

    import ask_widget
    text = ask_widget.add(path, text, site_dir)      # from build_awards.finish_page, when ASK_TAB is on

Off until Ask is live (build_awards.ASK_TAB, or NBN_ASK_TAB=1 for a preview). Until the Worker exists
(docs/ask_design.md, section 1) a question gets a "not open yet" note instead of an answer.
On phones the panel opens as a sheet across the bottom of the screen. It remembers whether you left it open.
"""
import html
import re

ENDPOINT = "https://api.nothingbutnumbers.net/api/ask"   # the Cloudflare Worker, on its own subdomain

GENERIC = ["Who's the best player right now?", "Who's winning MVP?", "Best three-point shooters this season",
           "Jaden Hardy salary"]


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
                f"Who's injured on the {t}?", f"Best contract on the {t}"]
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
                           "Jaden Hardy salary", "Who's winning MVP?"],
        "trade.html": ["Aaron Gordon contract", "Worst contract in the NBA?", "Who has the best contract?"],
        "skills.html": ["Who's the best rim protector?", "Best catch-and-shoot shooters", "Best isolation scorer"],
        "latest-games.html": ["Biggest comeback last night?", "Who had the most points last night?",
                              "What happened in the Blazers game?"],
        "lineups.html": ["Best defensive players who aren't centers", "Assists vs turnovers for guards"],
        "compare.html": ["Who's better, Luka or Giannis?", "Curry vs SGA this season"],
        "ball-screens.html": ["Who runs the most pick and roll?", "Most efficient roll men"],
        "play-types.html": ["Best isolation scorer", "Who's the best in transition?"],
        "shots.html": ["Which centers shoot the most threes?", "Best three-point shooters this season"],
    }
    return pages.get(name, GENERIC)


CSS = """
#ask-tab{position:fixed;right:20px;bottom:20px;z-index:40;font-family:Inter,system-ui,sans-serif;--ask:#6EA8FF;--ask2:#A78BFA}
#ask-open{display:flex;align-items:center;gap:9px;background:linear-gradient(135deg,var(--ask),var(--ask2));color:#0B0D12;border:0;
 border-radius:999px;padding:11px 19px 11px 16px;font:700 15px Inter,system-ui,sans-serif;letter-spacing:.01em;cursor:pointer;
 box-shadow:0 8px 28px rgba(110,168,255,.35),0 2px 8px rgba(0,0,0,.5);transition:transform .15s,box-shadow .15s}
#ask-open:hover{transform:translateY(-2px);box-shadow:0 12px 34px rgba(110,168,255,.5),0 2px 8px rgba(0,0,0,.5)}
#ask-open svg{width:18px;height:18px}
#ask-panel{display:none;position:absolute;right:0;bottom:0;width:384px;height:min(560px,80vh);background:#12141A;
 border:1px solid #2E323B;border-radius:16px;box-shadow:0 18px 50px rgba(0,0,0,.6);flex-direction:column;overflow:hidden}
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
#ask-body .try{font-size:11px;text-transform:uppercase;letter-spacing:.09em;color:#7C828D;margin:0 0 8px}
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
.ask-dots span{display:inline-block;width:6px;height:6px;margin:0 2px;border-radius:50%;background:#7C828D;animation:askb 1s infinite}
.ask-dots span:nth-child(2){animation-delay:.15s}.ask-dots span:nth-child(3){animation-delay:.3s}
@keyframes askb{0%,80%,100%{opacity:.3;transform:none}40%{opacity:1;transform:translateY(-3px)}}
#ask-form{display:flex;align-items:flex-end;gap:8px;margin:0 12px 10px;padding:8px 8px 8px 14px;background:#0C0E12;border:1px solid #2A2E37;border-radius:14px}
#ask-form:focus-within{border-color:var(--ask);box-shadow:0 0 0 3px rgba(110,168,255,.15)}
#ask-q{flex:1;background:transparent;color:#EEF0F3;border:0;resize:none;padding:7px 0;font:15px/1.4 Inter,system-ui,sans-serif;min-width:0;min-height:36px;max-height:140px;overflow-y:auto}
#ask-q:focus{outline:none}
#ask-go{flex:none;width:38px;height:38px;border-radius:10px;border:0;cursor:pointer;display:grid;place-items:center;
 background:linear-gradient(135deg,var(--ask),var(--ask2));color:#0B0D12}
#ask-go:disabled{opacity:.35;cursor:default}
#ask-foot{padding:0 18px 12px;font-size:11.5px;color:#7C828D}
#ask-foot a{color:#A3A8B2}
@media (max-width:600px){
 #ask-tab{right:14px;bottom:14px}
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
  var self=ls.get('nbn_self')==='1', prev=null, opened=false, busy=false, loader=null;
  function beacon(type,extra){ try{ var b=JSON.stringify(Object.assign({type:type,anon_id:anon,session_id:sess,self:self,page:location.pathname},extra||{}));
    if(tab.hasAttribute('data-live')) navigator.sendBeacon(tab.getAttribute('data-endpoint')+'/event', new Blob([b],{type:'text/plain'})); }catch(e){} }
  function grow(){ if(!q.offsetParent){ go.disabled=!q.value.trim(); return; } q.style.height='auto'; q.style.height=Math.min(q.scrollHeight,140)+'px'; go.disabled=busy||!q.value.trim(); }
  function set(open){ tab.classList.toggle('open',open); document.getElementById('ask-open').setAttribute('aria-expanded',open);
    if(open){ grow(); if(!opened){ opened=true; beacon('open'); } } if(open&&window.innerWidth>600) setTimeout(function(){q.focus();},50); }
  document.getElementById('ask-open').onclick=function(){set(true);};
  document.getElementById('ask-min').onclick=function(){set(false);};
  document.addEventListener('keydown',function(e){ if(e.key==='Escape'&&tab.classList.contains('open')) set(false); });
  q.addEventListener('input',grow);
  q.addEventListener('keydown',function(e){ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); send('typed'); } });
  document.getElementById('ask-ex').onclick=function(){ body.classList.toggle('ex'); if(body.classList.contains('ex')) body.scrollTop=0; };
  tab.querySelectorAll('.ask-chip').forEach(function(b){ b.onclick=function(){ q.value=b.getAttribute('data-q'); send('example'); }; });
  body.addEventListener('click',function(e){ var a=e.target.closest&&e.target.closest('a'); if(a&&body.contains(a)&&a.closest('.ans')) beacon('source',{href:a.getAttribute('href')}); });
  function say(text,cls){ var d=document.createElement('div'); d.className='ask-msg '+cls; d.textContent=text;
    body.appendChild(d); return d; }
  function show(d){ var top=d.offsetTop-body.offsetTop-8, fit=d.offsetHeight+16<=body.clientHeight;   // the chat scrolls, never the page
    body.scrollTop=Math.max(0, fit ? top+d.offsetHeight+16-body.clientHeight : top); }   // all of it if it fits (follow-up buttons too), else its top
  function chips(d,list,entry,wrap){ if(!list||!list.length) return; var w=document.createElement('div'); w.className='ask-follow';
    list.forEach(function(x){ var b=document.createElement('button'); b.type='button'; b.textContent=x;
      b.onclick=function(){ q.value=wrap?wrap(x):x; send(entry); }; w.appendChild(b); }); d.appendChild(w); }
  function answer(){ if(!loader) loader=new Promise(function(ok,no){ var s=document.createElement('script'); s.src='/ask/answer.js'; s.onload=ok; s.onerror=no; document.head.appendChild(s); }); return loader; }
  function send(entry){
    var t=q.value.trim(); if(!t||busy) return; q.value=''; busy=true; grow();
    body.classList.add('used'); body.classList.remove('ex'); say(t,'you');
    var wait=say('','bot'); wait.innerHTML='<span class="ask-dots"><span></span><span></span><span></span></span>'; body.scrollTop=body.scrollHeight;
    var done=function(){ busy=false; grow(); };
    if(!tab.hasAttribute('data-live')){ setTimeout(function(){ wait.textContent="Ask isn't open yet. It's coming soon: answers from this site's data, with the date and a link to the page."; show(wait); done(); },600); return; }
    answer();
    fetch(tab.getAttribute('data-endpoint'),{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:t,page:location.pathname,previous:prev,anon_id:anon,session_id:sess,entry:entry||'typed',self:self})})
      .then(function(r){return r.json();})
      .then(function(a){
        if(!a.spec){ wait.textContent=a.text||a.detail||"I couldn't answer that. Try asking another way."; show(wait); done(); return; }
        return answer().then(function(){ return window.NBNAsk.render(a.spec,{through:a.through,question:t}); }).then(function(r){
          wait.className='ask-msg bot ans'; wait.innerHTML=r.html;
          chips(wait,r.options,'clarify',function(x){ return t+' (I mean '+x+')'; });
          chips(wait,r.follow,'follow');
          prev={question:t,spec:a.spec}; show(wait); done(); });
      })
      .catch(function(){ wait.textContent="Ask couldn't be reached. Try again in a minute."; show(wait); done(); });
  }
  document.getElementById('ask-form').onsubmit=function(e){ e.preventDefault(); send('typed'); };
  grow();
})();
"""

ICONS = [("rank", "#"), ("odds", "%"), ("contract", "$"), ("salary", "$"), ("injur", "+"), ("tall", "↕"), ("college", "★"),
         ("pick", "★"), ("vs", "⇄"), ("better", "⇄"), ("by season", "↗"), ("jump", "↗"), ("playoffs", "%"), ("title", "%"),
         ("mvp", "★"), ("deserve", "★"), ("record", "%"), ("play", "▶"), ("game", "▶"), ("comeback", "▶"), ("last night", "▶")]


def _icon(q):
    low = q.lower()
    return next((ic for k, ic in ICONS if k in low), "▮")


def widget(questions, bottom=20, live=False, through=None):
    chips = "".join(f'<button type="button" class="ask-chip" data-q="{html.escape(x)}"><span class="ic">{_icon(x)}</span>'
                    f'<span>{html.escape(x)}</span><span class="ar">&#8594;</span></button>' for x in questions)
    style = f' style="bottom:{bottom}px"' if bottom != 20 else ""
    bubble = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linejoin="round" aria-hidden="true">'
              '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>')
    return (f'<div id="ask-tab" data-endpoint="{ENDPOINT}"{" data-live" if live else ""}{style}>'
            f'<button id="ask-open" type="button" aria-expanded="false" aria-controls="ask-panel">{bubble}Ask</button>'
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


def add(path, text, team_names, live=False):
    """The tab, its style and script, added before </body> (once)."""
    if 'id="ask-tab"' in text or "</body>" not in text:
        return text
    bottom = 88 if path.name == "trade.html" else 20          # above the trade machine's sticky verdict bar
    m = re.search(r"games through ([A-Z][a-z]{2} \d{1,2})", text, re.I)    # the page's own date, so the two never disagree
    block = f"<style>{CSS}</style>\n{widget(suggestions(path, text, team_names), bottom, live, m.group(1) if m else None)}\n<script>{JS}</script>\n"
    return text.replace("</body>", block + "</body>", 1)
