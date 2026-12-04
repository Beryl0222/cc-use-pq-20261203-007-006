
import {dot, maximum, need} from '../domain/validate.js';

// 矩阵按行存储：matrix[i][j] 为第 i 行第 j 列。全部为稠密矩阵，
// 规模由读数条数与待校参数（特征+漂移源+仪器）决定，通常很小。

export function zeros(rows:number, columns:number):number[][] {
  return Array.from({length:rows},()=>new Array<number>(columns).fill(0));
}

export function identity(size:number):number[][] {
  return Array.from({length:size},(_,i)=>Array.from({length:size},(_,j)=>i===j?1:0));
}

export function transpose(a:number[][]):number[][] {
  const rows=a.length, columns=a[0].length;
  const out=zeros(columns,rows);
  for (let i=0;i<rows;i++) for (let j=0;j<columns;j++) out[j][i]=a[i][j];
  return out;
}

export function multiply(a:number[][], b:number[][]):number[][] {
  need(a[0].length===b.length,'矩阵内维不符');
  const rows=a.length, inner=b.length, columns=b[0].length;
  const out=zeros(rows,columns);
  for (let i=0;i<rows;i++) {
    for (let k=0;k<inner;k++) {
      const aik=a[i][k];
      if (aik===0) continue;
      const row=b[k];
      for (let j=0;j<columns;j++) out[i][j]+=aik*row[j];
    }
  }
  return out;
}

export function matVec(a:number[][], x:number[]):number[] {
  need(a[0].length===x.length,'矩阵向量维数不符');
  return a.map(row=>dot(row,x));
}

export function add(a:number[][], b:number[][]):number[][] {
  need(a.length===b.length&&a[0].length===b[0].length,'矩阵形状不符');
  return a.map((row,i)=>row.map((v,j)=>v+b[i][j]));
}

export function scale(a:number[][], factor:number):number[][] {
  return a.map(row=>row.map(v=>v*factor));
}

// 对称矩阵的 Jacobi 特征分解：返回降序特征值与正交特征向量列。
// 与 gramSpectrum 同源，但这里返回完整向量，供白化与零空间投影使用。
export interface Spectrum {
  values:number[];
  vectors:number[][]; // vectors[i][k]：第 k 个特征向量的第 i 个分量
  steps:number;
  settled:boolean;
}

function jacobiRotation(m:number[][], q:number[][], i:number, j:number) {
  const cross=m[i][j];
  const gap=m[j][j]-m[i][i];
  const half=Math.atan2(2*cross,gap)/2;
  const c=Math.cos(half);
  const s=Math.sin(half);
  const a=m[i][i], b=m[j][j];
  m[i][i]=c*c*a-2*s*c*cross+s*s*b;
  m[j][j]=s*s*a+2*s*c*cross+c*c*b;
  m[i][j]=m[j][i]=0;
  for (let k=0;k<m.length;k++) {
    if (k!==i&&k!==j) {
      const x=m[k][i], y=m[k][j];
      m[k][i]=m[i][k]=c*x-s*y;
      m[k][j]=m[j][k]=s*x+c*y;
    }
    const x=q[k][i], y=q[k][j];
    q[k][i]=c*x-s*y;
    q[k][j]=s*x+c*y;
  }
}

export function symmetricEigen(symmetric:number[][], relative=1e-13):Spectrum {
  const n=symmetric.length;
  const m=symmetric.map(row=>row.slice());
  const q=identity(n);
  const floor=Math.max(1e-30, maximum(m.flat())*1e-14);
  let settled=n<2;
  let steps=0;
  for (;steps<n*n*80;steps++) {
    let at=-1, next=-1, largest=0;
    for (let i=0;i<n;i++) for (let j=i+1;j<n;j++) {
      const candidate=Math.abs(m[i][j]);
      if (candidate>largest) {at=i;next=j;largest=candidate;}
    }
    if (largest<=floor) {settled=true;break;}
    jacobiRotation(m,q,at,next);
  }
  const order=m.map((_,i)=>i).sort((a,b)=>m[b][b]-m[a][a]);
  const values=order.map(i=>m[i][i]);
  const vectors=zeros(n,n);
  for (let k=0;k<n;k++) for (let i=0;i<n;i++) vectors[i][k]=q[i][order[k]];
  const cutoff=Math.max(0,values[0]??0)*relative;
  return {values:values.map(v=>Math.max(0, v)), vectors, steps, settled:settled&&values.every(v=>v>=0||v>-cutoff)};
}

// 对称正定系统求解，先尝试 Cholesky；非正定（半定、近奇异）时回退到
// 谱分解伪逆。拟合中的信息矩阵总会带脊（先验），Cholesky 一般成功；
// 回退路径让极弱先验下的报告仍可计算。
export function solveSymmetric(system:number[][], rhs:number[]):number[] {
  need(system.length===system[0].length&&system.length===rhs.length,'对称系统维数不符');
  const n=system.length;
  const lower=zeros(n,n);
  let positive=true;
  for (let i=0;i<n&&positive;i++) {
    for (let j=0;j<=i;j++) {
      let sum=system[i][j];
      for (let k=0;k<j;k++) sum-=lower[i][k]*lower[j][k];
      if (i===j) {
        if (!(sum>1e-12)) {positive=false;break;}
        lower[i][j]=Math.sqrt(sum);
      } else lower[i][j]=sum/lower[j][j];
    }
  }
  if (positive) {
    const y=new Array<number>(n).fill(0);
    for (let i=0;i<n;i++) {
      let sum=rhs[i];
      for (let k=0;k<i;k++) sum-=lower[i][k]*y[k];
      y[i]=sum/lower[i][i];
    }
    const x=new Array<number>(n).fill(0);
    for (let i=n-1;i>=0;i--) {
      let sum=y[i];
      for (let k=i+1;k<n;k++) sum-=lower[k][i]*x[k];
      x[i]=sum/lower[i][i];
    }
    return x;
  }
  return pseudoInverseSolve(system,rhs);
}

export function pseudoInverseSolve(system:number[][], rhs:number[]):number[] {
  const spectrum=symmetricEigen(system);
  const n=system.length;
  const cutoff=Math.max(1e-30,(spectrum.values[0]??0)*1e-12);
  const out=new Array<number>(n).fill(0);
  for (let k=0;k<n;k++) {
    const value=spectrum.values[k];
    if (value<=cutoff) continue;
    let coefficient=0;
    for (let i=0;i<n;i++) coefficient+=spectrum.vectors[i][k]*rhs[i];
    coefficient/=value;
    for (let i=0;i<n;i++) out[i]+=spectrum.vectors[i][k]*coefficient;
  }
  return out;
}

// 协方差的平方根白化：C = V diag(lambda) V'，返回 W = V diag(1/sqrt(lambda)) V'，
// 使 W C W' = I。读数协方差必须正定（各表都有独立噪声项）。
export function whitener(covariance:number[][]):number[][] {
  const spectrum=symmetricEigen(covariance);
  const n=covariance.length;
  need(spectrum.values[n-1]>0,'读数协方差非正定，无法白化');
  const root=zeros(n,n);
  for (let k=0;k<n;k++) {
    const inv=1/Math.sqrt(spectrum.values[k]);
    for (let i=0;i<n;i++) for (let j=0;j<n;j++) {
      root[i][j]+=spectrum.vectors[i][k]*inv*spectrum.vectors[j][k];
    }
  }
  return root;
}

export function diagonal(values:number[]):number[][] {
  return values.map((v,i)=>values.map((u,j)=>i===j?v:0));
}
