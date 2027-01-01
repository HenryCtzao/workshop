#pragma once
// Small dense matrices for a 4-state filter. Row-major, zero-initialized, no inverse.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace tracking {
using std::size_t;
constexpr double pi=3.14159265358979323846;
constexpr double laser_sigma=.18, range_sigma=.28, angle_sigma=.012, speed_sigma=.22;
inline double sq(double x){return x*x;}
inline void require(bool ok, const char* what){
    if(!ok) throw std::runtime_error(what);
}

template<size_t M,size_t N> struct Mat {
    double a[M][N]{};
    double& operator()(size_t i,size_t j=0){return a[i][j];}
    double operator()(size_t i,size_t j=0) const{return a[i][j];}
};

template<size_t M> using Vec=Mat<M,1>;

template<size_t M> Mat<M,M> eye(){
    Mat<M,M> m;
    for(size_t i=0;i<M;++i)m(i,i)=1;
    return m;
}

template<size_t M,size_t N> Mat<N,M> tr(const Mat<M,N>& m){
    Mat<N,M> t;
    for(size_t i=0;i<M;++i)for(size_t j=0;j<N;++j)t(j,i)=m(i,j);
    return t;
}

template<size_t M,size_t N,size_t K>
Mat<M,K> operator*(const Mat<M,N>& x,const Mat<N,K>& y){
    Mat<M,K> z;
    for(size_t i=0;i<M;++i)for(size_t k=0;k<K;++k)
        for(size_t j=0;j<N;++j)z(i,k)+=x(i,j)*y(j,k);
    return z;
}

template<size_t M,size_t N>
Mat<M,N> operator+(Mat<M,N> a,const Mat<M,N>& b){
    for(size_t i=0;i<M;++i)for(size_t j=0;j<N;++j)a(i,j)+=b(i,j);
    return a;
}

template<size_t M,size_t N>
Mat<M,N> operator-(Mat<M,N> a,const Mat<M,N>& b){
    for(size_t i=0;i<M;++i)for(size_t j=0;j<N;++j)a(i,j)-=b(i,j);
    return a;
}

template<size_t M> void symmetrize(Mat<M,M>& a){
    for(size_t i=0;i<M;++i)for(size_t j=0;j<i;++j)
        a(i,j)=a(j,i)=.5*(a(i,j)+a(j,i));
}

template<size_t M> Mat<M,M> cholesky(const Mat<M,M>& a){
    Mat<M,M> L;
    for(size_t i=0;i<M;++i)for(size_t j=0;j<=i;++j){
        double v=a(i,j);
        for(size_t k=0;k<j;++k)v-=L(i,k)*L(j,k);
        if(i==j){
            require(std::isfinite(v)&&v>0,"covariance is not positive definite");
            L(i,j)=std::sqrt(v);
        }else L(i,j)=v/L(j,j);
    }
    return L;
}

template<size_t M,size_t K>
Mat<M,K> solve(const Mat<M,M>& L,Mat<M,K> b){
    for(size_t k=0;k<K;++k){
        for(size_t i=0;i<M;++i){
            for(size_t j=0;j<i;++j)b(i,k)-=L(i,j)*b(j,k);
            b(i,k)/=L(i,i);
        }
        for(size_t i=M;i-- >0;){
            for(size_t j=i+1;j<M;++j)b(i,k)-=L(j,i)*b(j,k);
            b(i,k)/=L(i,i);
        }
    }
    return b;
}

enum class Kind {Lidar,Radar};

struct Hit{
    Kind kind;
    int capture,arrival;                  // milliseconds on a common clock
    double a,b,c=0;                       // x,y or range,bearing,range rate
    void validate() const{
        require(capture>0 && arrival>=capture && arrival<=86400000,"invalid observation time");
        require(std::abs(a)<1e6 && std::abs(b)<1e6 && std::abs(c)<1e6,"invalid measurement");
        if(kind==Kind::Radar)require(a>0 && std::abs(b)<=pi,"invalid polar measurement");
    }
};

struct RadarView{Vec<3> predicted; Mat<3,4> jacobian;};
inline RadarView radar_model(const Vec<4>& x){
    RadarView view;
    const double r=std::hypot(x(0),x(1));
    require(std::isfinite(r) && r>1e-5,"undefined radar bearing near origin");
    const double u=x(0)/r,v=x(1)/r,vr=u*x(2)+v*x(3);
    auto &h=view.predicted;auto &H=view.jacobian;
    h(0)=r;h(1)=std::atan2(x(1),x(0));h(2)=vr;
    H(0,0)=u;H(0,1)=v;
    H(1,0)=-v/r;H(1,1)=u/r;
    H(2,0)=(x(2)-vr*u)/r;H(2,1)=(x(3)-vr*v)/r;
    H(2,2)=u;H(2,3)=v;
    return view;
}

struct Verdict{bool accepted;double nis;};

struct Filter {
    int time=0;
    Vec<4> x;
    Mat<4,4> P;

    Filter(double px,double py){
        require(std::abs(px)<1e6 && std::abs(py)<1e6,"invalid initial detection");
        x(0)=px;x(1)=py;
        P(0,0)=P(1,1)=sq(laser_sigma);
        P(2,2)=P(3,3)=sq(12.);
    }
    void predict(int now){
        require(now>=time && now<=86400000,"noncausal prediction");
        if(now==time)return;
        const double dt=(now-time)/1000.,q=3.;
        auto F=eye<4>();
        Mat<4,4> Q;
        for(size_t i=0;i<2;++i){
            F(i,i+2)=dt;
            Q(i,i)=q*dt*dt*dt/3.;
            Q(i,i+2)=Q(i+2,i)=q*dt*dt/2.;
            Q(i+2,i+2)=q*dt;
        }
        x=F*x;
        P=F*P*tr(F)+Q;
        symmetrize(P);time=now;
    }
    template<size_t N>
    Verdict correct(const Mat<N,4>& H,const Vec<N>& e,const Mat<N,N>& R,bool gate){
        const auto hp=H*P;
        const auto lower=cholesky(hp*tr(H)+R);
        const double nis=(tr(e)*solve(lower,e))(0);
        require(nis>=0 && std::isfinite(nis),"invalid normalized innovation");
        if(gate && nis>(N==2?9.210:11.345))return {false,nis};
        const auto gain=tr(solve(lower,hp));
        x=x+gain*e;
        const auto left=eye<4>()-gain*H;
        P=left*P*tr(left)+gain*R*tr(gain);
        symmetrize(P);
        cholesky(P);
        for(size_t i=0;i<4;++i)require(std::isfinite(x(i)),"nonfinite estimate");
        return {true,nis};
    }
    Verdict update(const Hit& z,bool gate){
        predict(z.capture);
        if(z.kind==Kind::Lidar){
            Mat<2,4> H; H(0,0)=H(1,1)=1.;
            Mat<2,2> R; R(0,0)=R(1,1)=sq(laser_sigma);
            Vec<2> e; e(0)=z.a-x(0);e(1)=z.b-x(1);
            return correct(H,e,R,gate);
        }
        const auto h=radar_model(x);
        Vec<3> e;
        e(0)=z.a-h.predicted(0);
        e(1)=std::remainder(z.b-h.predicted(1),2*pi);
        e(2)=z.c-h.predicted(2);
        Mat<3,3> R; R(0,0)=sq(range_sigma);R(1,1)=sq(angle_sigma);R(2,2)=sq(speed_sigma);
        return correct(h.jacobian,e,R,gate);
    }
};
} // namespace tracking
