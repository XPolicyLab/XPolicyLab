/* Perspective-correct CPU z buffer. Input vertices are (u*z,v*z,z).
 * Clip each triangle to the optical near plane before perspective division. */
#include <math.h>
#include <stdint.h>
#include <string.h>

static void triangle(double a[3], double b[3], double c[3], int h, int w, float *depth) {
    double ax=a[0]/a[2], ay=a[1]/a[2], bx=b[0]/b[2], by=b[1]/b[2];
    double cx=c[0]/c[2], cy=c[1]/c[2];
    double den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
    if (fabs(den)<1e-12) return;
    int x0=(int)fmax(0,fmin(w,ceil(fmin(ax,fmin(bx,cx)))));
    int x1=(int)fmin(w-1,fmax(-1,floor(fmax(ax,fmax(bx,cx)))));
    int y0=(int)fmax(0,fmin(h,ceil(fmin(ay,fmin(by,cy)))));
    int y1=(int)fmin(h-1,fmax(-1,floor(fmax(ay,fmax(by,cy)))));
    for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++){
        double p=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/den;
        double q=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/den, r=1-p-q;
        if(p<0||q<0||r<0) continue;
        double z=1/(p/a[2]+q/b[2]+r/c[2]);
        if(z<depth[y*w+x]) depth[y*w+x]=(float)z;
    }
}

void render(double *vertices,int32_t *faces,int n,int h,int w,float *depth){
    const double near=.001;
    for(int i=0;i<n;i++){
        double poly[4][3]; int k=0;
        for(int j=0;j<3;j++){
            double *a=vertices+3*faces[3*i+j], *b=vertices+3*faces[3*i+(j+1)%3];
            if(a[2]>=near) memcpy(poly[k++],a,3*sizeof(double));
            if((a[2]>=near)!=(b[2]>=near)){
                double t=(near-a[2])/(b[2]-a[2]);
                for(int s=0;s<3;s++) poly[k][s]=a[s]+t*(b[s]-a[s]);
                k++;
            }
        }
        for(int j=2;j<k;j++) triangle(poly[0],poly[j-1],poly[j],h,w,depth);
    }
}
