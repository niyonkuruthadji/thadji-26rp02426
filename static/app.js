const colors = ['#5b7cfa','#31b77a','#f5a623','#ef5da8','#7d63d9','#22b8cf','#a4b7cc','#db6b56'];
let dataset = 'customers';

const apiUrlInput = document.getElementById('apiUrl');
const apiStatus = document.getElementById('apiStatus');
const apiError = document.getElementById('apiError');
if (apiUrlInput) apiUrlInput.value = localStorage.getItem('segmentationApiUrl') || '';

function formatNumber(value) {
  if (value === null || value === undefined) return '—';
  return Number(value).toLocaleString(undefined, {maximumFractionDigits: 2});
}

async function run() {
  document.getElementById('loading').classList.remove('hidden');
  apiError.classList.add('hidden');
  const k = document.getElementById('clusters').value;
  try {
    const apiBase = apiUrlInput.value.trim().replace(/\/+$/, '');
    const response = await fetch(`${apiBase}/api/run/${dataset}?k=${k}`);
    if (!response.ok) throw new Error(`API returned HTTP ${response.status}`);
    const data = await response.json();
    render(data);
  } catch (error) {
    apiError.textContent = `Could not reach the Python API. Enter the API URL from your Hugging Face Space and check that the Space is running. (${error.message})`;
    apiError.classList.remove('hidden');
  } finally {
    document.getElementById('loading').classList.add('hidden');
  }
}

function render(data) {
  document.getElementById('pageTitle').textContent = data.title;
  document.getElementById('datasetName').textContent = dataset === 'customers' ? 'ISOKO SUPERMARKET' : 'RWANDA AGRICULTURE';
  document.getElementById('rows').textContent = data.rows;
  document.getElementById('cleaning').textContent = `${data.duplicates_removed} duplicate rows removed`;
  document.getElementById('silhouette').textContent = data.silhouette.toFixed(3);
  document.getElementById('db').textContent = data.davies_bouldin.toFixed(3);
  document.getElementById('ari').textContent = data.ari.toFixed(3);
  document.getElementById('variance').textContent = `${(data.explained_variance.reduce((a,b)=>a+b,0)*100).toFixed(1)}% variance`;
  renderScatter(data);
  renderScoreChart(data.scores);
  renderProfiles(data);
}

function renderScatter(data) {
  const width = 620, height = 260, pad = 28;
  const xs = data.points.map(p=>p.x), ys = data.points.map(p=>p.y);
  const minX=Math.min(...xs), maxX=Math.max(...xs), minY=Math.min(...ys), maxY=Math.max(...ys);
  const sx=x=>pad+(x-minX)/(maxX-minX)*(width-pad*2);
  const sy=y=>height-pad-(y-minY)/(maxY-minY)*(height-pad*2);
  let html = `<svg viewBox="0 0 ${width} ${height}" aria-label="PCA scatter plot">`;
  for(let i=0;i<=4;i++) {
    const y=pad+i*(height-pad*2)/4;
    html += `<line x1="${pad}" y1="${y}" x2="${width-pad}" y2="${y}" stroke="#edf1f5"/>`;
  }
  data.points.forEach(p=>{
    html+=`<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.2" fill="${colors[p.cluster%colors.length]}" fill-opacity=".72"><title>${p.id}: ${p.segment}</title></circle>`;
  });
  html += `<text x="${pad}" y="${height-8}" fill="#9aa5b5" font-size="9">PC1</text><text x="${width-pad-18}" y="${height-8}" fill="#9aa5b5" font-size="9">PC2</text></svg>`;
  document.getElementById('scatter').innerHTML=html;
}

function renderScoreChart(scores) {
  const width=280,height=250,pad=32;
  const values=scores.map(s=>s.silhouette), min=Math.min(...values)-.05, max=Math.max(...values)+.05;
  const x=i=>pad+i*(width-pad*2)/(scores.length-1);
  const y=v=>height-pad-(v-min)/(max-min)*(height-pad*2);
  let html=`<svg viewBox="0 0 ${width} ${height}">`;
  for(let i=0;i<4;i++) {
    const yy=pad+i*(height-pad*2)/3;
    html+=`<line x1="${pad}" y1="${yy}" x2="${width-pad}" y2="${yy}" stroke="#edf1f5"/>`;
  }
  const selected=Number(document.getElementById('clusters').value);
  let path='';
  scores.forEach((s,i)=>{
    const px=x(i), py=y(s.silhouette);
    path += `${i?'L':'M'} ${px} ${py} `;
  });
  html+=`<path d="${path}" fill="none" stroke="#5b7cfa" stroke-width="2.5"/>`;
  scores.forEach((s,i)=>{
    const px=x(i),py=y(s.silhouette), selectedClass=s.k===selected;
    html+=`<circle cx="${px}" cy="${py}" r="${selectedClass?5:3}" fill="${selectedClass?'#5b7cfa':'white'}" stroke="#5b7cfa" stroke-width="2"><title>k=${s.k}: ${s.silhouette.toFixed(3)}</title></circle>`;
    html+=`<text x="${px-3}" y="${height-10}" fill="#9aa5b5" font-size="9">${s.k}</text>`;
  });
  html+='</svg>';
  document.getElementById('scoreChart').innerHTML=html;
}

function renderProfiles(data) {
  document.getElementById('profileCards').innerHTML=data.profiles.map((p,i)=>`
    <article class="profile-card">
      <div class="profile-head"><strong><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colors[i%colors.length]};margin-right:7px"></span>${p.segment}</strong><span>${p.size} · ${p.share}%</span></div>
      <p><b>Recommended action:</b> ${p.action}</p>
    </article>`).join('');
}

document.querySelectorAll('.dataset').forEach(button=>{
  button.addEventListener('click',()=>{
    document.querySelectorAll('.dataset').forEach(b=>b.classList.remove('active'));
    button.classList.add('active');
    dataset=button.dataset.dataset;
    run();
  });
});
document.getElementById('clusters').addEventListener('input',e=>document.getElementById('kValue').textContent=e.target.value);
document.getElementById('clusters').addEventListener('change',run);
document.getElementById('runButton').addEventListener('click',run);
document.getElementById('exportButton').addEventListener('click',()=>{
  window.print();
});
if (document.getElementById('saveApi')) {
  document.getElementById('saveApi').addEventListener('click',()=>{
    const value=apiUrlInput.value.trim().replace(/\/+$/, '');
    apiUrlInput.value=value;
    localStorage.setItem('segmentationApiUrl',value);
    apiStatus.textContent=value ? `API URL saved: ${value}` : 'Using the current site as the API.';
    run();
  });
}
run();
