'use strict';
const $ = selector => document.querySelector(selector);
const root = document.documentElement;
root.classList.add('js');

// The title is framed by two mirrored bundles of looping paths.
function drawThreads() {
  const group = $('#threads');
  const ns = 'http://www.w3.org/2000/svg';
  for (let i = 0; i <= 42; i++) {
    const t = i / 42;
    const line = document.createElementNS(ns, 'path');
    line.setAttribute('d', [
      'M -15', 38 + 230*t,
      'C', 115+125*t, 20+270*t, 95+245*t, 510-115*t, 315+95*t, 385-139*t,
      'C', 585-48*t, 214-82*t, 200-85*t, 38+290*t, 147+66*t, 314+86*t,
      'C', 104+38*t, 530-45*t, 300-150*t, 480+185*t, -45, 637-152*t
    ].join(' '));
    line.setAttribute('stroke-opacity', .19 + .4 * Math.sin(Math.PI * t));
    group.append(line);
  }
}
drawThreads();

const preference = matchMedia('(prefers-color-scheme: dark)');
function applyTheme(theme) {
  root.dataset.theme = theme || (preference.matches ? 'dark' : 'light');
  $('#theme').setAttribute('aria-label', 'Switch to ' + (root.dataset.theme === 'dark' ? 'light' : 'dark') + ' theme');
}
let theme = root.dataset.theme;
applyTheme(theme);
preference.addEventListener('change', () => applyTheme(theme));
$('#theme').addEventListener('click', () => {
  theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  applyTheme(theme);
  try { localStorage.setItem('redapt-theme', theme); } catch {}
});

// Keep navigation usable on narrow screens and highlight the current section.
const menu = $('#menu');
function setMenu(open) {
  menu.setAttribute('aria-expanded', String(open));
  $('nav').classList.toggle('open', open);
}
menu.addEventListener('click', () => setMenu(!$('nav.open')));
document.addEventListener('click', event => {
  if (!event.target.closest('nav') || event.target.closest('nav a')) setMenu(false);
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && $('nav.open')) {
    setMenu(false);
    menu.focus();
  }
});
$('nav').addEventListener('focusout', event => {
  if (!$('nav').contains(event.relatedTarget)) setMenu(false);
});
const links = Array.from(document.querySelectorAll('#sections a'));
function trackSection() {
  const current = window.innerHeight + window.scrollY >= document.body.scrollHeight - 2
    ? links.at(-1)
    : links.filter(link => $(link.hash).getBoundingClientRect().top <= 125).at(-1);
  if ((current ?? null) === $('#sections [aria-current]')) return;
  for (const link of links) {
    if (link === current) link.setAttribute('aria-current', 'location');
    else link.removeAttribute('aria-current');
  }
}
addEventListener('scroll', trackSection, {passive: true});
addEventListener('resize', trackSection);
trackSection();

// Table 1. Use the paper's reported average and pool the problem sets within each domain.
// Every benchmark has fewer than 10,000 trials. Each two-decimal score
// therefore recovers a unique integer count, avoiding double rounding.
function pooled(scores, trials) {
  const hits = scores.reduce((sum,pct,i) => sum + Math.round(pct*trials[i]/100), 0);
  return 100*hits / trials.reduce((a,b) => a+b);
}
const metrics = [
  {value: row => row[6], note: 'Average of the three math and two code benchmarks, with equal weight for each benchmark.'},
  {value: row => pooled(row.slice(0,3), [30*32,30*32,30*32]), note: 'Competition math covers 30 problems each from AIME25, AIME26 and HMMT25.'},
  {value: row => pooled(row.slice(3,5), [279*4,131*4]), note: 'Code accuracy pools 279 problems from LiveCodeBench v5 and 131 from v6.'},
  {value: row => row[5], note: 'BFCL multi-turn measures success on 800 conversations across the four Qwen3 models.'}
];
function compare(index) {
  const {value,note} = metrics[index];
  const scores = benchmarks.map(({name,rows}) => ({
    name,
    points: [0,3,5].map(row => value(rows[row]))
  })).filter(item => item.points[0] !== null);
  const series = ['Starting model', 'SFT + OPD without recurrence', 'ReDAPT'];
  const scale = score => score + '%';
  $('#comparison').innerHTML = scores.map(({name,points}) => {
    const min = Math.min(...points);
    // Offset nearly coincident markers vertically so both methods stay visible.
    const dots = points.map((score,i) => {
      const close = points.some((v,j) => j !== i && Math.abs(score-v) < 5);
      const lift = close ? (i === 1 ? -6 : 6) : 0;
      return `<i class="dot s${i}" style="left:${scale(score)};margin-top:${lift}px" title="${series[i]} · ${score.toFixed(2)}%"></i>`;
    }).join('');
    const values = points.map((score,i) =>
      `<span class="s${i}"><span class="sr">${series[i]} </span>${score.toFixed(2)}</span>`
    ).join('');
    return `<div class="score-row"><div>${name}</div>
      <div class="track" aria-hidden="true">
        <i class="range" style="left:${scale(min)};width:${scale(Math.max(...points)-min)}"></i>${dots}
      </div>
      <div class="values">${values}</div></div>`;
  }).join('');
  $('#description').textContent = note;
}
function bindSwitch(selector, render) {
  const buttons = document.querySelectorAll(selector + ' button');
  buttons.forEach((button, i) => {
    if (button.getAttribute('aria-pressed') === 'true') render(i);
    button.addEventListener('click', () => {
      buttons.forEach(other => other.setAttribute('aria-pressed', String(other === button)));
      render(i);
    });
  });
}
bindSwitch('#metric', compare);

const model = $('#model');
benchmarks.forEach(({name}, i) => model.add(new Option(name, i)));
model.value = '2';
function showTable() {
  const {rows,name} = benchmarks[model.selectedIndex];
  const labels = ['Starting model', 'OPD only', 'SFT only', 'SFT + OPD', 'Looped + SFT', 'ReDAPT'];
  const columns = ['AIME25', 'AIME26', 'HMMT25', 'LCB v5', 'LCB v6', 'BFCL', 'Avg.'];
  const maxima = columns.map((_, j) => Math.max(...rows.map(row => row[j])));
  const body = rows.map((row, i) => {
    const cells = row.map((x,j) => {
      if (x === null) return '<td aria-label="Not evaluated">—</td>';
      const s = x.toFixed(2);
      return `<td>${x === maxima[j] ? '<strong>'+s+'</strong>' : s}</td>`;
    });
    return `<tr><th scope="row">${labels[i]}</th>${cells.join('')}</tr>`;
  });
  $('#scores').innerHTML = `<table><caption class="sr">${name} · benchmark scores in percent</caption>
    <thead><tr><th scope="col">Method</th>${columns.map(c=>'<th scope="col">'+c+'</th>').join('')}</tr></thead>
    <tbody>${body.join('')}</tbody></table>`;
}
model.addEventListener('change', showTable);
showTable();

// Three controlled comparisons from Tables 3b, 5 and 6.
function bars(id, groups, max, unit, series) {
  $(id).innerHTML = groups.map(([label,...values]) => {
    const chart = values.map((v,i) => {
      const amount = unit === 'pts' ? '+' + v.toFixed(2) : v.toFixed(2) + '%';
      return `<div class="bar"><i style="width:${v/max*100}%"></i>
        <span><span class="sr">${series[i] || ''} </span>${amount}</span></div>`;
    });
    return `<div class="pair-row"><span>${label}</span><div>${chart.join('')}</div></div>`;
  }).join('');
}
bars('#passes', [['1 pass',49.34,0.07],['2 passes',35.14,4.10],['3 passes',1.46,72.99]], 80, '%', ['OPD only','SFT only']);
bars('#difficulty', [['Hard',7.81,14.54],['Other',4.83,2.25],['All',5.69,5.80]], 16, 'pts', ['Non-recurrent','Looped']);
const updates = [
  [75.31,79.69,57.50,57.17,50.38],
  [74.90,79.79,59.69,58.15,48.66],
  [79.06,83.65,63.23,64.61,60.50],
  [76.67,83.65,61.04,65.41,56.87],
  benchmarks[1].rows[5]
];
function updatedPass() {
  const labels = ['None', 'Pass 1', 'Pass 2', 'Pass 3', 'All three'];
  const groups = updates.map((row,i) => [labels[i],row[$('#task').selectedIndex]]);
  bars('#updates', groups, 100, '%', []);
}
$('#task').addEventListener('change', updatedPass);
updatedPass();

// Let readers inspect the original figures at full resolution, even on a phone.
const viewer = $('dialog');
const pan = $('.pan');
for (const a of document.querySelectorAll('figure > a')) {
  a.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || !viewer.showModal) return;
    event.preventDefault();
    const image = $('.pan img');
    image.src = $('.toolbar a').href = a.href;
    image.alt = a.querySelector('img').alt;
    pan.classList.remove('zoom');
    viewer.showModal();
    pan.scrollLeft = 0;
    root.classList.add('viewing');
  });
}
pan.addEventListener('click', event => {
  const fraction = (pan.scrollLeft + event.clientX - pan.getBoundingClientRect().left) / pan.scrollWidth;
  pan.classList.toggle('zoom');
  pan.scrollLeft = fraction * pan.scrollWidth - pan.clientWidth/2;
});
$('.toolbar button').addEventListener('click', () => viewer.close());
viewer.addEventListener('click', event => {
  if (event.target === viewer) viewer.close();
});
viewer.addEventListener('close', () => root.classList.remove('viewing'));

// Chromium can open a local .bib as a document instead of downloading it.
if (location.protocol === 'file:') {
  const file = new Blob([$('pre code').textContent + '\n'], {type:'application/x-bibtex'});
  $('[download]').href = URL.createObjectURL(file);
}
const copy = $('#copy');
let reset;
copy.addEventListener('click', async () => {
  const text = $('pre code');
  let copied = false;
  try {
    await navigator.clipboard.writeText(text.textContent);
    copied = true;
  } catch {
    const selection = getSelection();
    selection.selectAllChildren(text);
    try { copied = document.execCommand('copy'); } catch {}
    if (copied) selection.removeAllRanges();
  }
  $('#copy span').textContent = copied ? 'Copied' : 'Text selected';
  clearTimeout(reset);
  reset = setTimeout(() => $('#copy span').textContent = 'Copy', 2200);
});

// Table 2. Each depth has its own checkpoint. One pass uses the matched baseline.
const depths = [
  benchmarks[2].rows[3],
  [81.98,85.31,66.67,75.09,69.27,50.75,75.66],
  benchmarks[2].rows[5],
  [81.04,84.58,66.67,76.52,69.66,51.50,75.69]
];
bindSwitch('#depth', index => {
  const passes = index + 1;
  const row = depths[index];
  const visits = 18 + passes * 18;
  const core = Array.from({length:passes}, (_,i) => `<div>Pass ${i+1}</div>`).join('');
  $('#layers').innerHTML = `<div>In</div>${core}<div>Out</div>`;
  const scores = [['Layer visits',visits], ['HMMT25',row[2]], ['LCB v6',row[4]], ['BFCL',row[5]], ['Avg.',row[6]]];
  $('#depth-info').innerHTML = scores.map(([label,value],i) =>
    `<div>${label}<b>${i ? value.toFixed(2)+'%' : value}</b></div>`).join('');
});
