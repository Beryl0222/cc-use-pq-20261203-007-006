
import {distinct,id,list,need,quantity,record,sum} from '../domain/validate.js';
import type {Problem,SolveRules} from '../domain/problem.js';
import {balance} from '../numeric/balance.js';
import {prepare} from '../support/prepare.js';

export interface Probe {
  name:string;
  arcs:string[];
  measured:number|null;
  variance:number;
  meter:string;
  driftSources:string[];
  evidence:string|null;
}

export function probes(problem:Problem,raw:unknown):Probe[] {
  const known=new Set(problem.arcs.map(e=>e.id));
  return distinct(list(raw,1,200,'业务读数',value=>{
    const d=record(value,['name','arcs','measured','variance'],['meter','driftSources','evidence'],'业务读数');
    const arcs=distinct(list(d.arcs,1,30000,'读数覆盖连接',v=>id(v,'连接')),v=>v,'同一读数');
    need(arcs.every(e=>known.has(e)),'读数涉及未登记连接');
    return {
      name:id(d.name,'读数'),
      arcs,
      measured:d.measured===null?null:quantity(d.measured,0,1e9,'实测量'),
      variance:quantity(d.variance,1e-10,1e12,'读数方差'),
      meter:d.meter===undefined?id(d.name,'计量器'):id(d.meter,'计量器'),
      driftSources:d.driftSources===undefined?[]:
        distinct(list(d.driftSources,0,20,'漂移来源',v=>id(v,'漂移来源')),v=>v,'漂移来源'),
      evidence:d.evidence===undefined?null:id(d.evidence,'抄表证据'),
    };
  }),p=>p.name,'读数');
}

export interface DuplicateGroup {
  evidence:string;
  members:string[];
  canonical:string;
}

// 同一批货在两处被两台表记下，但两份抄表若指向同一抄表证据（同一读数），
// 它们不是两个独立证据。这里按证据键归并，并核对归并成员的范围与实测量一致。
export function duplicateGroups(selected:Probe[]):DuplicateGroup[] {
  const groups=new Map<string,Probe[]>();
  for (const p of selected) {
    if (p.evidence===null) continue;
    const members=groups.get(p.evidence)??[];
    members.push(p);
    groups.set(p.evidence,members);
  }
  const out:DuplicateGroup[]=[];
  for (const [evidence,members] of groups) {
    const scope=members[0].arcs.slice().sort();
    for (const p of members) {
      need(p.arcs.slice().sort().join('|')===scope.join('|'),'同一抄表证据覆盖的连接不一致：'+evidence);
      need(p.measured===members[0].measured,'同一抄表证据的实测量不一致：'+evidence);
    }
    const ordered=members.map(p=>p.name).sort();
    out.push({evidence,members:ordered,canonical:ordered[0]});
  }
  return out.sort((a,b)=>a.evidence<b.evidence?-1:1);
}

function overlap(arcs:string[], weights:Map<string,string[]>) {
  const shared=new Set<string>();
  for (const name of arcs) {
    const tags=weights.get(name)!;
    if (tags.length>1) for (const tag of tags) shared.add(tag);
  }
  return [...shared].sort();
}

export function reportObservations(problem:Problem,rules:SolveRules,raw:unknown) {
  const d=record(raw,['probes'],[],'读数核对');
  const selected=probes(problem,d.probes);
  const base=prepare(problem);
  if (base.state==='infeasible') return base;
  const k=base.kernel;
  const r=balance(k,rules);
  const index=new Map(problem.arcs.map((v,i)=>[v.id,i]));
  const byId=new Map<string,string[]>();
  for (const p of selected) {
    for (const e of p.arcs) {
      const tags=byId.get(e)??[];
      tags.push(p.name);
      byId.set(e,tags);
    }
  }
  const active=new Set(k.support.active.map(e=>e.original));
  const working=r.values;
  const ready=r.status==='converged'&&working;
  const readings=selected.map(p=>{
    const positions=p.arcs.map(e=>index.get(e)!);
    const prediction=ready&&working?sum(positions.map(i=>working[i])):null;
    const mismatch=prediction===null||p.measured===null?null:prediction-p.measured;
    return {
      name:p.name,measured:p.measured,calculated:prediction,
      standardized:mismatch===null?null:mismatch/Math.sqrt(p.variance),
      certainlyZero:positions.every(i=>!active.has(i)),
      sharedWith:overlap(p.arcs,byId).filter(name=>name!==p.name),
      scope:p.arcs,
    };
  });
  const use=readings.filter(v=>v.standardized!==null&&v.sharedWith.length===0);
  return {
    state:r.status,inputHash:k.inputHash,
    readings,
    unsharedRms:use.length?Math.sqrt(sum(use.map(v=>v.standardized!**2))/use.length):null,
    independent:use.length,
    overlapping:readings.filter(v=>v.sharedWith.length>0).length,
  };
}
