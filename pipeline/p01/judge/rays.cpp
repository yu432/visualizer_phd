// Pixel-centre rays. Avoid replacing distorted long edges by straight segments.
// V is in camera coordinates. K contains f,cx,cy,k from COLMAP SIMPLE_RADIAL.
#include "visible.cpp"
extern "C" void silhouette(const P *v,const int32_t *f,int n,const double *K,int w,int h,unsigned char *out){
 Scene s; s.ts.reserve(n);
 for(int i=0;i<n;++i){
  P a=v[f[i*3]],b=v[f[i*3+1]],c=v[f[i*3+2]],mid;
  for(int k=0;k<3;++k)mid[k]=(a[k]+b[k]+c[k])/3.;
  s.ts.push_back({a,b,c,mid});
 }
 s.build(0,n);
 for(int j=0;j<h;++j)for(int i=0;i<w;++i){
  double x=(i+.5-K[1])/K[0],y=(j+.5-K[2])/K[0],kr=K[3]*(x*x+y*y),t=1;
  // Solve t*(1+k*r^2*t^2)=1 for the local monotone branch.
  for(int r=0;r<5;r++)t-=(t*(1+kr*t*t)-1)/(1+3*kr*t*t);
  P d={x*t+1.e-14,y*t+1.e-14,1},inv={1/d[0],1/d[1],1};
  out[j*w+i]=s.hit(0,P{0,0,0},d,inv);
 }
}
