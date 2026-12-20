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

ENDPOINT = "/api/ask"          # the Cloudflare Worker's route (not deployed yet)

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
            return [f"Where does {who} rank this season?", f"{who}'s scoring by season",
                    f"Is {last} on a good contract?", f"How tall is {who}?"]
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
                           "Jaden Hardy salary", "What happened with Gary Trent Jr.'s contract?"],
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
#ask-tab{position:fixed;right:16px;bottom:16px;z-index:40;font-family:Inter,system-ui,sans-serif}
#ask-open{display:flex;align-items:center;gap:8px;background:#6EA8FF;color:#0E1014;border:0;border-radius:999px;
 padding:10px 16px;font:600 14px Inter,system-ui,sans-serif;cursor:pointer;box-shadow:0 6px 20px rgba(0,0,0,.45)}
#ask-open:hover{filter:brightness(1.08)}
#ask-panel{display:none;position:absolute;right:0;bottom:0;width:360px;max-height:min(520px,80vh);background:#15171C;
 border:1px solid #2E323B;border-radius:12px;box-shadow:0 12px 36px rgba(0,0,0,.55);flex-direction:column;overflow:hidden}
#ask-tab.open #ask-panel{display:flex}
#ask-tab.open #ask-open{display:none}
#ask-head{display:flex;align-items:center;justify-content:space-between;padding:10px 12px 10px 14px;border-bottom:1px solid #23262D}
#ask-head b{font-size:14px;color:#EEF0F3}
#ask-head span{font-size:11px;color:#7C828D;margin-left:6px;text-transform:uppercase;letter-spacing:.06em}
#ask-min{background:none;border:0;color:#A3A8B2;font-size:20px;line-height:1;cursor:pointer;padding:2px 6px;border-radius:6px}
#ask-min:hover{background:#23262D;color:#EEF0F3}
#ask-body{padding:12px 14px;overflow-y:auto;flex:1;font-size:13px;color:#A3A8B2;line-height:1.45}
#ask-body p{margin:0 0 10px}
.ask-chip{display:block;width:100%;text-align:left;background:#1B1E25;color:#EEF0F3;border:1px solid #2A2E37;border-radius:8px;
 padding:8px 10px;margin:0 0 6px;font:13px Inter,system-ui,sans-serif;cursor:pointer}
.ask-chip:hover{border-color:#6EA8FF}
.ask-msg{background:#1B1E25;border-radius:8px;padding:8px 10px;margin:8px 0 0;color:#EEF0F3}
.ask-msg.you{background:#22324D}
#ask-form{display:flex;gap:6px;padding:10px 12px;border-top:1px solid #23262D}
#ask-q{flex:1;background:#0E1014;color:#EEF0F3;border:1px solid #2A2E37;border-radius:8px;padding:9px 10px;font:14px Inter,system-ui,sans-serif;min-width:0}
#ask-q:focus{outline:none;border-color:#6EA8FF}
#ask-go{background:#6EA8FF;color:#0E1014;border:0;border-radius:8px;padding:0 12px;font:600 13px Inter,system-ui,sans-serif;cursor:pointer}
#ask-foot{padding:0 14px 10px;font-size:11px;color:#7C828D}
#ask-foot a{color:#A3A8B2}
@media (max-width:600px){
 #ask-tab{right:12px;bottom:12px}
 #ask-tab.open{left:0;right:0;bottom:0}
 #ask-panel{position:fixed;left:0;right:0;bottom:0;width:auto;max-height:85vh;border-radius:14px 14px 0 0}
}
"""

JS = """
(function(){
  var tab=document.getElementById('ask-tab'); if(!tab) return;
  var q=document.getElementById('ask-q'), body=document.getElementById('ask-body'), KEY='nbn-ask-open';
  function set(open){ tab.classList.toggle('open',open); document.getElementById('ask-open').setAttribute('aria-expanded',open);
    try{localStorage.setItem(KEY,open?'1':'0');}catch(e){} if(open&&window.innerWidth>600) setTimeout(function(){q.focus();},50); }
  try{ if(localStorage.getItem(KEY)==='1' && window.innerWidth>600) set(true); }catch(e){}
  document.getElementById('ask-open').onclick=function(){set(true);};
  document.getElementById('ask-min').onclick=function(){set(false);};
  document.addEventListener('keydown',function(e){ if(e.key==='Escape'&&tab.classList.contains('open')) set(false); });
  tab.querySelectorAll('.ask-chip').forEach(function(b){ b.onclick=function(){ q.value=b.textContent; send(); }; });
  function say(text,cls){ var d=document.createElement('div'); d.className='ask-msg'+(cls?' '+cls:''); d.textContent=text;
    body.appendChild(d); body.scrollTop=body.scrollHeight; return d; }
  function send(){
    var t=q.value.trim(); if(!t) return; q.value=''; say(t,'you');
    var ep=tab.getAttribute('data-endpoint');
    if(!tab.hasAttribute('data-live')){ say("Ask isn't open yet. It's coming soon: answers from this site's data, with the date and a link to the page."); return; }
    var wait=say('…');
    fetch(ep,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:t,page:location.pathname})})
      .then(function(r){return r.json();}).then(function(a){ wait.textContent=a.text||a.explanation||"I couldn't answer that."; })
      .catch(function(){ wait.textContent="Ask couldn't be reached. Try again in a minute."; });
  }
  document.getElementById('ask-form').onsubmit=function(e){ e.preventDefault(); send(); };
})();
"""


def widget(questions, bottom=16, live=False):
    chips = "".join(f'<button type="button" class="ask-chip">{html.escape(x)}</button>' for x in questions)
    style = f' style="bottom:{bottom}px"' if bottom != 16 else ""
    return (f'<div id="ask-tab" data-endpoint="{ENDPOINT}"{" data-live" if live else ""}{style}>'
            f'<button id="ask-open" type="button" aria-expanded="false" aria-controls="ask-panel">'
            f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true">'
            f'<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>Ask</button>'
            f'<div id="ask-panel" role="dialog" aria-label="Ask about the NBA">'
            f'<div id="ask-head"><div><b>Ask</b><span>experimental</span></div>'
            f'<button id="ask-min" type="button" aria-label="Minimize">&#8211;</button></div>'
            f'<div id="ask-body"><p>Ask about any player, team, contract, award race, injury or game on this site. '
            f'Answers come from our data, through last night\'s games.</p>{chips}</div>'
            f'<form id="ask-form"><input id="ask-q" maxlength="300" autocomplete="off" placeholder="Ask a question"/>'
            f'<button id="ask-go" type="submit">Ask</button></form>'
            f'<div id="ask-foot">No news or rumors: just our numbers. <a href="method.html">How it works</a></div>'
            f'</div></div>')


def add(path, text, team_names, live=False):
    """The tab, its style and script, added before </body> (once)."""
    if 'id="ask-tab"' in text or "</body>" not in text:
        return text
    bottom = 84 if path.name == "trade.html" else 16          # above the trade machine's sticky verdict bar
    block = f"<style>{CSS}</style>\n{widget(suggestions(path, text, team_names), bottom, live)}\n<script>{JS}</script>\n"
    return text.replace("</body>", block + "</body>", 1)
