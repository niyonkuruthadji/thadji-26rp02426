const colors = ['#5b7cfa','#31b77a','#f5a623','#ef5da8','#7d63d9','#22b8cf','#a4b7cc','#db6b56'];
const featureSets = {
  customers: ['Age','MonthlyIncome_RWF','VisitsPerMonth','AvgBasket_RWF','MoMoPayment_Percent','Distance_km','Membership_Months'],
  farms: ['FarmSize_ha','Altitude_m','Rainfall_mm','Fertilizer_kg_per_ha','Yield_t_per_ha','MarketDistance_km','Irrigated_Percent']
};
const cache = {};
let dataset = 'customers';
const assetBase = new URL('.', document.currentScript.src);

const actions = {
  'Affluent Big-Basket Shoppers': 'Home delivery or click-and-collect, VIP loyalty, and premium bundles.',
  'Middle-Income Regular Families': 'Family bulk bundles and weekend basket-builder offers.',
  'Loyal Frequent Neighbours': 'Daily-essential discounts, visit stamps, and cash-friendly promotions.',
  'Young Digital Budget Shoppers': 'MoMo cash-back, mobile coupons, small packs, and referral rewards.',
  'Highland Intensive Farms': 'Terracing, erosion control, and climate-smart potato/bean seeds.',
  'Dry Eastern Lowland Farms': 'Prioritize irrigation, water harvesting, and drought-tolerant varieties.',
  'Peri-urban Commercial Farms': 'Provide cooperative, processor, export, and commercial credit links.',
  'Remote Hillside Subsistence Farms': 'Improve fertiliser and seed access through village collection points.'
};

function parseCsv(text) {
  const rows = [];
  let row = [], value = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const char = text[i];
    if (char === '"' && quoted && text[i + 1] === '"') { value += '"'; i++; }
    else if (char === '"') quoted = !quoted;
    else if (char === ',' && !quoted) { row.push(value); value = ''; }
    else if ((char === '\n' || char === '\r') && !quoted) {
      if (char === '\r' && text[i + 1] === '\n') i++;
      row.push(value);
      if (row.some(cell => cell !== '')) rows.push(row);
      row = [];
      value = '';
    } else value += char;
  }
  if (value || row.length) { row.push(value); rows.push(row); }
  const headers = rows.shift();
  return rows.map(values => Object.fromEntries(headers.map((key, index) => [key, values[index] ?? ''])));
}

function median(values) {
  const sorted = values.slice().sort((a,b)=>a-b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle-1] + sorted[middle]) / 2;
}

function cleanRows(rows, kind) {
  const seen = new Set();
  const unique = rows.filter(row => {
    const key = Object.values(row).join('\u001f');
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  const columns = kind === 'customers'
    ? ['Age','MonthlyIncome_RWF','Distance_km']
    : ['Rainfall_mm','Fertilizer_kg_per_ha','Yield_t_per_ha'];
  for (const column of columns) {
    const values = unique.map(row => Number(row[column])).filter(Number.isFinite);
    const fill = median(values);
    for (const row of unique) {
      if (row[column] === '' || !Number.isFinite(Number(row[column]))) row[column] = String(fill);
    }
  }
  return unique;
}

function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  };
}

function squaredDistance(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
  return sum;
}

function kmeans(data, k, seed) {
  const random = seededRandom(seed);
  let best = null;
  for (let attempt = 0; attempt < 5; attempt++) {
    const centers = [data[Math.floor(random() * data.length)].slice()];
    const closest = data.map(point => squaredDistance(point, centers[0]));
    while (centers.length < k) {
      const total = closest.reduce((sum, distance) => sum + distance, 0);
      let chosen = -1;
      if (total > 0) {
        let target = random() * total;
        for (let i = 0; i < closest.length; i++) {
          target -= closest[i];
          if (target <= 0) { chosen = i; break; }
        }
      }
      if (chosen < 0 || centers.some(center => squaredDistance(center, data[chosen]) === 0)) {
        chosen = data.findIndex(point => !centers.some(center => squaredDistance(center, point) === 0));
      }
      centers.push(data[chosen].slice());
      for (let i = 0; i < data.length; i++) {
        closest[i] = Math.min(closest[i], squaredDistance(data[i], data[chosen]));
      }
    }

    let labels = new Array(data.length).fill(-1);
    for (let iteration = 0; iteration < 100; iteration++) {
      let changed = false;
      for (let i = 0; i < data.length; i++) {
        let nearest = 0, distance = Infinity;
        for (let c = 0; c < k; c++) {
          const candidate = squaredDistance(data[i], centers[c]);
          if (candidate < distance) { distance = candidate; nearest = c; }
        }
        if (labels[i] !== nearest) { labels[i] = nearest; changed = true; }
      }
      const sums = Array.from({length:k},()=>new Array(data[0].length).fill(0));
      const counts = new Array(k).fill(0);
      for (let i = 0; i < data.length; i++) {
        counts[labels[i]]++;
        for (let f = 0; f < data[i].length; f++) sums[labels[i]][f] += data[i][f];
      }
      for (let c = 0; c < k; c++) {
        if (!counts[c]) {
          let farthest = 0, farthestDistance = -1;
          for (let i = 0; i < data.length; i++) {
            const distance = squaredDistance(data[i], centers[labels[i]]);
            if (distance > farthestDistance) { farthest = i; farthestDistance = distance; }
          }
          centers[c] = data[farthest].slice();
          labels[farthest] = c;
          changed = true;
        } else {
          centers[c] = sums[c].map(value => value / counts[c]);
        }
      }
      if (!changed) break;
    }
    const inertia = data.reduce((sum, point, i) => sum + squaredDistance(point, centers[labels[i]]), 0);
    if (!best || inertia < best.inertia) best = {labels:labels.slice(), centers:centers.map(center=>center.slice()), inertia};
  }
  return best;
}

function pairwiseDistances(data) {
  const n = data.length, matrix = Array.from({length:n},()=>new Float32Array(n));
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    const distance = Math.sqrt(squaredDistance(data[i],data[j]));
    matrix[i][j] = distance;
    matrix[j][i] = distance;
  }
  return matrix;
}

function silhouette(labels, distances) {
  const groups = new Map();
  labels.forEach((label,index)=>{
    if (!groups.has(label)) groups.set(label,[]);
    groups.get(label).push(index);
  });
  let total = 0;
  for (let i = 0; i < labels.length; i++) {
    const own = groups.get(labels[i]);
    if (own.length < 2) continue;
    let a = 0;
    for (const j of own) if (j !== i) a += distances[i][j];
    a /= own.length - 1;
    let b = Infinity;
    for (const [label,members] of groups) if (label !== labels[i]) {
      let average = 0;
      for (const j of members) average += distances[i][j];
      b = Math.min(b, average / members.length);
    }
    total += (b - a) / Math.max(a,b);
  }
  return total / labels.length;
}

function daviesBouldin(data, labels, centers) {
  const k = centers.length, scatter = new Array(k).fill(0), counts = new Array(k).fill(0);
  for (let i = 0; i < data.length; i++) {
    scatter[labels[i]] += Math.sqrt(squaredDistance(data[i],centers[labels[i]]));
    counts[labels[i]]++;
  }
  for (let c = 0; c < k; c++) scatter[c] /= counts[c] || 1;
  let total = 0;
  for (let i = 0; i < k; i++) {
    let worst = 0;
    for (let j = 0; j < k; j++) if (i !== j) {
      const distance = Math.sqrt(squaredDistance(centers[i],centers[j]));
      worst = Math.max(worst, (scatter[i] + scatter[j]) / (distance || Number.EPSILON));
    }
    total += worst;
  }
  return total / k;
}

function wardLabels(data, k) {
  let groups = data.map((point,index)=>({members:[index],sum:point.slice(),size:1}));
  while (groups.length > k) {
    let bestI = 0, bestJ = 1, bestDistance = Infinity;
    for (let i = 0; i < groups.length; i++) for (let j = i + 1; j < groups.length; j++) {
      const a = groups[i], b = groups[j];
      let centroidDistance = 0;
      for (let f = 0; f < a.sum.length; f++) {
        const difference = a.sum[f] / a.size - b.sum[f] / b.size;
        centroidDistance += difference * difference;
      }
      const distance = (2 * a.size * b.size / (a.size + b.size)) * centroidDistance;
      if (distance < bestDistance) { bestDistance = distance; bestI = i; bestJ = j; }
    }
    const a = groups[bestI], b = groups[bestJ];
    groups[bestI] = {members:a.members.concat(b.members),sum:a.sum.map((value,i)=>value+b.sum[i]),size:a.size+b.size};
    groups.splice(bestJ,1);
  }
  const labels = new Array(data.length);
  groups.forEach((group,label)=>group.members.forEach(index=>labels[index]=label));
  return labels;
}

function choose2(value) { return value * (value - 1) / 2; }

function adjustedRandIndex(a,b) {
  const table = new Map(), rows = new Map(), columns = new Map();
  for (let i = 0; i < a.length; i++) {
    const key = `${a[i]}:${b[i]}`;
    table.set(key,(table.get(key)||0)+1);
    rows.set(a[i],(rows.get(a[i])||0)+1);
    columns.set(b[i],(columns.get(b[i])||0)+1);
  }
  const index = Array.from(table.values()).reduce((sum,n)=>sum+choose2(n),0);
  const rowPairs = Array.from(rows.values()).reduce((sum,n)=>sum+choose2(n),0);
  const columnPairs = Array.from(columns.values()).reduce((sum,n)=>sum+choose2(n),0);
  const totalPairs = choose2(a.length);
  const expected = rowPairs * columnPairs / totalPairs;
  const maximum = (rowPairs + columnPairs) / 2;
  return maximum === expected ? 1 : (index - expected) / (maximum - expected);
}

function pca2(data) {
  const dimensions = data[0].length;
  const matrix = Array.from({length:dimensions},(_,i)=>
    Array.from({length:dimensions},(_,j)=>
      data.reduce((sum,row)=>sum+row[i]*row[j],0)/(data.length-1)));
  const vectors = Array.from({length:dimensions},(_,i)=>
    Array.from({length:dimensions},(_,j)=>i===j?1:0));
  for (let iteration = 0; iteration < dimensions * dimensions * 20; iteration++) {
    let p=0,q=1,largest=0;
    for (let i=0;i<dimensions;i++) for (let j=i+1;j<dimensions;j++) {
      if (Math.abs(matrix[i][j])>largest) { largest=Math.abs(matrix[i][j]);p=i;q=j; }
    }
    if (largest < 1e-10) break;
    const apq=matrix[p][q];
    const tau=(matrix[q][q]-matrix[p][p])/(2*apq);
    const t=(tau>=0?1:-1)/(Math.abs(tau)+Math.sqrt(1+tau*tau));
    const c=1/Math.sqrt(1+t*t),s=t*c;
    matrix[p][p]-=t*apq; matrix[q][q]+=t*apq; matrix[p][q]=0; matrix[q][p]=0;
    for (let r=0;r<dimensions;r++) if (r!==p&&r!==q) {
      const arp=matrix[r][p],arq=matrix[r][q];
      matrix[r][p]=matrix[p][r]=c*arp-s*arq;
      matrix[r][q]=matrix[q][r]=s*arp+c*arq;
    }
    for (let r=0;r<dimensions;r++) {
      const vrp=vectors[r][p],vrq=vectors[r][q];
      vectors[r][p]=c*vrp-s*vrq;
      vectors[r][q]=s*vrp+c*vrq;
    }
  }
  const order=matrix.map((row,index)=>({index,value:row[index]})).sort((a,b)=>b.value-a.value);
  const total=order.reduce((sum,item)=>sum+item.value,0);
  const axes=order.slice(0,2).map(item=>vectors.map(row=>row[item.index]));
  const points=data.map(row=>axes.map(axis=>row.reduce((sum,value,index)=>sum+value*axis[index],0)));
  return {points,variance:order.slice(0,2).map(item=>item.value/total)};
}

function getSegmentName(kind, profile, profiles) {
  const rows=Array.from(profiles.values());
  if (kind==='customers') {
    if (profile.MonthlyIncome_RWF===Math.max(...rows.map(row=>row.MonthlyIncome_RWF))) return 'Affluent Big-Basket Shoppers';
    if (profile.Age===Math.min(...rows.map(row=>row.Age))) return 'Young Digital Budget Shoppers';
    if (profile.VisitsPerMonth===Math.max(...rows.map(row=>row.VisitsPerMonth))) return 'Loyal Frequent Neighbours';
    return 'Middle-Income Regular Families';
  }
  if (profile.Yield_t_per_ha===Math.max(...rows.map(row=>row.Yield_t_per_ha))) return 'Peri-urban Commercial Farms';
  if (profile.Rainfall_mm===Math.min(...rows.map(row=>row.Rainfall_mm))) return 'Dry Eastern Lowland Farms';
  if (profile.MarketDistance_km===Math.max(...rows.map(row=>row.MarketDistance_km))) return 'Remote Hillside Subsistence Farms';
  return 'Highland Intensive Farms';
}

async function loadRows(kind) {
  if (cache[kind]) return cache[kind];
  const file=kind==='customers'?'isoko_customers.csv':'rwanda_farms.csv';
  const url=new URL(file,assetBase);
  const response=await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${file} (HTTP ${response.status})`);
  cache[kind]=parseCsv(await response.text());
  return cache[kind];
}

function analyse(kind, rawRows, k) {
  const features=featureSets[kind], rows=cleanRows(rawRows.map(row=>({...row})),kind);
  const raw=rows.map(row=>features.map(feature=>Number(row[feature])));
  const transformed=raw.map(row=>row.slice());
  if (kind==='customers') {
    const incomeIndex=features.indexOf('MonthlyIncome_RWF'), basketIndex=features.indexOf('AvgBasket_RWF');
    transformed.forEach(row=>{row[incomeIndex]=Math.log1p(row[incomeIndex]);row[basketIndex]=Math.log1p(row[basketIndex]);});
  }
  const means=features.map((_,f)=>transformed.reduce((sum,row)=>sum+row[f],0)/transformed.length);
  const scales=features.map((_,f)=>Math.sqrt(transformed.reduce((sum,row)=>sum+(row[f]-means[f])**2,0)/transformed.length)||1);
  const X=transformed.map(row=>row.map((value,f)=>(value-means[f])/scales[f]));
  const distances=pairwiseDistances(X);
  const candidateModels=[];
  const scores=[];
  for (let candidate=2;candidate<=8;candidate++) {
    const model=kmeans(X,candidate,42+candidate+(kind==='farms'?100:0));
    candidateModels.push(model);
    scores.push({k:candidate,inertia:model.inertia,silhouette:silhouette(model.labels,distances)});
  }
  const model=candidateModels[k-2], labels=model.labels;
  const profileSums=new Map(), profileCounts=new Map();
  labels.forEach((label,index)=>{
    if (!profileSums.has(label)) {profileSums.set(label,new Array(features.length).fill(0));profileCounts.set(label,0);}
    const sum=profileSums.get(label);raw[index].forEach((value,f)=>sum[f]+=value);
    profileCounts.set(label,profileCounts.get(label)+1);
  });
  const profiles=new Map();
  for (const [label,sum] of profileSums) {
    const profile={Size:profileCounts.get(label)};
    features.forEach((feature,f)=>profile[feature]=sum[f]/profile.Size);
    profiles.set(label,profile);
  }
  const names=new Map();
  for (const [label,profile] of profiles) names.set(label,getSegmentName(kind,profile,profiles));
  const pca=pca2(X), ward=wardLabels(X,k);
  const profileRows=Array.from(profiles,([label,profile])=>{
    const name=names.get(label);
    return {cluster:label,segment:name,size:profile.Size,share:Math.round(profile.Size/rows.length*1000)/10,action:actions[name],values:Object.fromEntries(features.map(feature=>[feature,profile[feature]]))};
  }).sort((a,b)=>a.cluster-b.cluster);
  return {
    title:kind==='customers'?'Isoko Customer Segmentation':'Rwanda Farm Segmentation',
    dataset:kind,rows:rows.length,original_rows:rawRows.length,duplicates_removed:rawRows.length-rows.length,k,
    features,silhouette:silhouette(labels,distances),
    davies_bouldin:daviesBouldin(X,labels,model.centers),
    ari:adjustedRandIndex(labels,ward),
    explained_variance:pca.variance,scores,
    profiles:profileRows,
    points:pca.points.map((point,index)=>({
      id:rows[index][kind==='customers'?'CustomerID':'FarmID'],
      x:point[0],y:point[1],cluster:labels[index],segment:names.get(labels[index])
    }))
  };
}

async function run() {
  const loading=document.getElementById('loading'), error=document.getElementById('loadError');
  loading.classList.remove('hidden');
  error.classList.add('hidden');
  try {
    const rawRows=await loadRows(dataset);
    const result=analyse(dataset,rawRows,Number(document.getElementById('clusters').value));
    render(result);
  } catch (exception) {
    error.textContent=`Could not load or analyse this dataset: ${exception.message}`;
    error.classList.remove('hidden');
  } finally {
    loading.classList.add('hidden');
  }
}

function render(data) {
  document.getElementById('pageTitle').textContent=data.title;
  document.getElementById('datasetName').textContent=dataset==='customers'?'ISOKO SUPERMARKET':'RWANDA AGRICULTURE';
  document.getElementById('rows').textContent=data.rows;
  document.getElementById('cleaning').textContent=`${data.duplicates_removed} duplicate rows removed`;
  document.getElementById('silhouette').textContent=data.silhouette.toFixed(3);
  document.getElementById('db').textContent=data.davies_bouldin.toFixed(3);
  document.getElementById('ari').textContent=data.ari.toFixed(3);
  document.getElementById('variance').textContent=`${(data.explained_variance.reduce((a,b)=>a+b,0)*100).toFixed(1)}% variance`;
  renderScatter(data);
  renderScoreChart(data.scores);
  renderProfiles(data);
}

function renderScatter(data) {
  const width=620,height=260,pad=28,xs=data.points.map(p=>p.x),ys=data.points.map(p=>p.y);
  const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
  const sx=x=>pad+(x-minX)/(maxX-minX||1)*(width-pad*2);
  const sy=y=>height-pad-(y-minY)/(maxY-minY||1)*(height-pad*2);
  let html=`<svg viewBox="0 0 ${width} ${height}" aria-label="PCA scatter plot">`;
  for(let i=0;i<=4;i++){const y=pad+i*(height-pad*2)/4;html+=`<line x1="${pad}" y1="${y}" x2="${width-pad}" y2="${y}" stroke="#edf1f5"/>`;}
  data.points.forEach(p=>{html+=`<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="3.2" fill="${colors[p.cluster%colors.length]}" fill-opacity=".72"><title>${p.id}: ${p.segment}</title></circle>`;});
  html+=`<text x="${pad}" y="${height-8}" fill="#9aa5b5" font-size="9">PC1</text><text x="${width-pad-18}" y="${height-8}" fill="#9aa5b5" font-size="9">PC2</text></svg>`;
  document.getElementById('scatter').innerHTML=html;
}

function renderScoreChart(scores) {
  const width=280,height=250,pad=32,values=scores.map(s=>s.silhouette);
  const min=Math.min(...values)-.05,max=Math.max(...values)+.05;
  const x=i=>pad+i*(width-pad*2)/(scores.length-1),y=value=>height-pad-(value-min)/(max-min||1)*(height-pad*2);
  let html=`<svg viewBox="0 0 ${width} ${height}">`;
  for(let i=0;i<4;i++){const yy=pad+i*(height-pad*2)/3;html+=`<line x1="${pad}" y1="${yy}" x2="${width-pad}" y2="${yy}" stroke="#edf1f5"/>`;}
  const selected=Number(document.getElementById('clusters').value);
  let path='';
  scores.forEach((score,index)=>{path+=`${index?'L':'M'} ${x(index)} ${y(score.silhouette)} `;});
  html+=`<path d="${path}" fill="none" stroke="#5b7cfa" stroke-width="2.5"/>`;
  scores.forEach((score,index)=>{
    const px=x(index),py=y(score.silhouette),chosen=score.k===selected;
    html+=`<circle cx="${px}" cy="${py}" r="${chosen?5:3}" fill="${chosen?'#5b7cfa':'white'}" stroke="#5b7cfa" stroke-width="2"><title>k=${score.k}: ${score.silhouette.toFixed(3)}</title></circle><text x="${px-3}" y="${height-10}" fill="#9aa5b5" font-size="9">${score.k}</text>`;
  });
  document.getElementById('scoreChart').innerHTML=`${html}</svg>`;
}

function renderProfiles(data) {
  document.getElementById('profileCards').innerHTML=data.profiles.map((profile,index)=>`
    <article class="profile-card">
      <div class="profile-head"><strong><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${colors[index%colors.length]};margin-right:7px"></span>${profile.segment}</strong><span>${profile.size} · ${profile.share}%</span></div>
      <p><b>Recommended action:</b> ${profile.action}</p>
    </article>`).join('');
}

document.querySelectorAll('.dataset').forEach(button=>{
  button.addEventListener('click',()=>{
    document.querySelectorAll('.dataset').forEach(item=>item.classList.remove('active'));
    button.classList.add('active');
    dataset=button.dataset.dataset;
    run();
  });
});
document.getElementById('clusters').addEventListener('input',event=>document.getElementById('kValue').textContent=event.target.value);
document.getElementById('clusters').addEventListener('change',run);
document.getElementById('runButton').addEventListener('click',run);
document.getElementById('exportButton').addEventListener('click',()=>window.print());
run();
