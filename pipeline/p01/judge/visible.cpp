// Keep a surface sample if a ray towards one of 17 external orthographic views escapes.
// Coordinates are divided by the common known length before testing for occlusion.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
struct P {
 double x[3];
 double& operator[](int a){return x[a];}
 double operator[](int a)const{return x[a];}
 P operator-(P b)const{return {x[0]-b[0],x[1]-b[1],x[2]-b[2]};}
 P cross(P b)const{return {x[1]*b[2]-x[2]*b[1],x[2]*b[0]-x[0]*b[2],x[0]*b[1]-x[1]*b[0]};}
 double dot(P b)const{return x[0]*b[0]+x[1]*b[1]+x[2]*b[2];}
};
struct Tri{P a,b,c,mid;};
struct Node{P lo,hi;int start,end,l=-1,r=-1;};
struct Scene{
 vector<Node> nodes;
 vector<Tri> ts;
 int build(int a,int b){
  P lo={1e9,1e9,1e9},hi={-1e9,-1e9,-1e9};
  for(int i=a;i<b;++i)for(auto p:{ts[i].a,ts[i].b,ts[i].c})
   for(int k=0;k<3;++k){lo[k]=min(lo[k],p[k]-1e-10);hi[k]=max(hi[k],p[k]+1e-10);}
  int id=nodes.size();nodes.push_back({lo,hi,a,b});
  if(b-a>8){
   P ext=hi-lo;int j=0;for(int k=1;k<3;++k)if(ext[k]>ext[j])j=k;
   int h=(a+b)/2;
   nth_element(ts.begin()+a,ts.begin()+h,ts.begin()+b,[j](const Tri& t,const Tri& u){return t.mid[j]<u.mid[j];});
   int l=build(a,h),r=build(h,b);
   nodes[id].l=l;nodes[id].r=r;
  }
  return id;
 }
 bool hit(int id,P p,P d,P inv)const{
  auto& n=nodes[id];double lo=1e-7,hi=100;
  for(int k=0;k<3;++k){
   double a=(n.lo[k]-p[k])*inv[k],b=(n.hi[k]-p[k])*inv[k];
   lo=max(lo,min(a,b));hi=min(hi,max(a,b));if(lo>hi)return false;
  }
  if(n.l!=-1)return hit(n.l,p,d,inv)||hit(n.r,p,d,inv);
  for(int i=n.start;i<n.end;i++){
   auto& t=ts[i];P u=t.b-t.a,v=t.c-t.a,s=d.cross(v);double det=u.dot(s);
   if(abs(det)<1e-14)continue;
   P w=p-t.a;double beta=w.dot(s)/det;if(beta<0||beta>1)continue;
   P z=w.cross(u);double gamma=d.dot(z)/det;
   if(gamma>=0&&gamma+beta<=1&&v.dot(z)/det>1e-7)return true;
  }
  return false;
 }
};
extern "C" void mask(const P* v,const int32_t* f,int m,const P* points,int n,unsigned char* out){
 Scene s; s.ts.reserve(m);
 for(int i=0;i<m;i++){
  P a=v[f[3*i]],b=v[f[3*i+1]],c=v[f[3*i+2]],mid;
  for(int k=0;k<3;k++)mid[k]=(a[k]+b[k]+c[k])/3.;
  s.ts.push_back({a,b,c,mid});
 }
 s.build(0,m);
 vector<P> views={{1e-14,1e-14,1}};
 for(double angle:{0.,.68})for(int j=0;j<8;j++){
  double t=j*acos(-1.)/4.;
  views.push_back({cos(t)*cos(angle)+1e-14,sin(t)*cos(angle)+1e-14,sin(angle)+1e-14});
 }
 for(auto d:views){
  P inv={1/d[0],1/d[1],1/d[2]};
  for(int i=0;i<n;i++)if(!out[i]&&!s.hit(0,points[i],d,inv))out[i]=1;
 }
}
