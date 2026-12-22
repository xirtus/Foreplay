// The private butterfly results live only across the read/write fence
// of each Stockham stage. WaveValue is a packed fp16 pair or a vec2f.
struct Butterfly { sum: WaveValue, difference: WaveValue }
fn cmul(a:vec2f,b:vec2f) -> vec2f {
    return vec2f(a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y);
}
fn fft_index(i:u32,vertical:bool) -> u32 {
    return select(i,(i%32u)*64u+i/32u,vertical);
}
fn stockham(lane:u32,n:u32,vertical:bool) {
    // Each stage has 1024 butterflies. The stride is a multiple of all
    // half-spans, so all four butterflies per lane use the same phase.
    const BATCH=1024u/LANES;
    var scratch:array<Butterfly,BATCH>;
    for (var span=1u;span<n;span*=2u) {
        let k=lane%span;
        let angle=3.14159265*f32(k)/f32(span);
        let phase=vec2f(cos(angle),sin(angle));
        for (var j=0u;j<BATCH;j++) {
            let i=lane+LANES*j;
            let first=(i/(n/2u))*n+(i%(n/2u));
            let a=wave_decode(ocean[fft_index(first,vertical)]);
            let b=cmul(wave_decode(ocean[fft_index(first+n/2u,vertical)]),phase);
            scratch[j]=Butterfly(wave_encode(a+b),wave_encode(a-b));
        }
        workgroupBarrier();
        for (var j=0u;j<BATCH;j++) {
            let i=lane+LANES*j;
            let dst=i*2u-k;
            ocean[fft_index(dst,vertical)]=scratch[j].sum;
            ocean[fft_index(dst+span,vertical)]=scratch[j].difference;
        }
        workgroupBarrier();
    }
}
fn opposite(i:u32) -> u32 {
    return ((32u-i/64u)&31u)*64u+((64u-i%64u)&63u);
}
fn evolve(i:u32,positive:vec2f,negative:vec2f) -> vec2f {
    // Pair h0(k) and conj(h0(-k)); the inverse transform is real.
    let x=i%64u;
    let y=i/64u;
    let k=vec2f(vec2u(min(x,64u-x),min(y,32u-y)));
    let a=frame.time*sqrt(9.81*length(k)*0.52);
    let phase=vec2f(cos(a),sin(a));
    return cmul(positive,phase)+cmul(negative,phase)*vec2f(1,-1);
}
// The phase depends only on |k|. One owner writes H(k) and conj(H(k))
// before the FFT's first barrier. DC and the three Nyquist intersections
// are their own partners. Both directed source modes still contribute.
fn stage_wave_pair(i:u32,neg:u32,a:vec2f,b:vec2f) {
    let h=evolve(i,a,b);
    ocean[i]=wave_encode(h);
    if(i!=neg){ocean[neg]=wave_encode(h*vec2f(1.0,-1.0));}
}
fn inverse_transform(lane:u32) {
    workgroupBarrier();
    stockham(lane,64u,false);
    stockham(lane,32u,true);
}
fn wave(p:vec2i) -> f32 {
    return wave_decode(ocean[u32(p.x&63)+u32(p.y&31)*64u]).x;
}
fn swell(p:vec2f) -> vec3f {
    let grid=vec2i(floor(p));
    let uv=fract(p);
    let a=wave(grid);
    let b=wave(grid+vec2i(1,0));
    let c=wave(grid+vec2i(0,1));
    let d=wave(grid+vec2i(1,1));
    // Interpolate centered gradients. A one-sided difference creates
    // discontinuities at cell boundaries under grazing specular light.
    let dx0=mix(b-wave(grid-vec2i(1,0)),wave(grid+vec2i(2,0))-a,uv.x);
    let dx1=mix(d-wave(grid+vec2i(-1,1)),wave(grid+vec2i(2,1))-c,uv.x);
    let dz0=mix(c-wave(grid-vec2i(0,1)),wave(grid+vec2i(0,2))-a,uv.y);
    let dz1=mix(d-wave(grid+vec2i(1,-1)),wave(grid+vec2i(1,2))-b,uv.y);
    return vec3f(mix(mix(a,b,uv.x),mix(c,d,uv.x),uv.y),
        0.5*mix(dx0,dx1,uv.y),0.5*mix(dz0,dz1,uv.x));
}

// Ray hits carry a distance and the attributes needed by the shading pass.
// 0 sky, 1 sea, 2 basalt, 3 masonry, 4 timber, 5 pine, 6 brass,
// 7 roof, 8 flame, 9 coat, 10 cape, 11 grass, 12 distant headland.
struct Surface {
    t:f32, kind:u32, n:vec3f, ao:f32, local:f32,
}
fn record(hit:ptr<function,Surface>,t:f32,kind:u32,n:vec3f,ao:f32,local:f32) {
    if (t>0.02 && t<(*hit).t) { *hit=Surface(t,kind,n,ao,local); }
}
fn block(hit:ptr<function,Surface>,ro:vec3f,rd:vec3f,c:vec3f,r:vec3f,kind:u32,ao:f32) {
    let inv=1.0/select(rd,vec3f(0.000001),abs(rd)<vec3f(0.000001));
    let k=(c-ro)*inv;
    let half_size=r*abs(inv);
    let a=k-half_size;
    let b=k+half_size;
    let near=max(max(a.x,a.y),a.z);
    // Use fixed-point slab endpoints only for grazing rays. A cutout
    // must not flip between two surfaces when a backend contracts an FMA.
    let far=min(min(b.x,b.y),b.z);
    if (near>=(*hit).t || near<=0.02 || near>far+0.002) {return;}
    if (near+0.002>=far) {
        let dir=vec3i(rd*32768.0);
        let distance_q=(vec3i(round(c*4096.0))-vec3i(round(ro*4096.0)))*select(vec3i(-1),vec3i(1),dir>=vec3i(0));
        let extent=vec3i(round(r*4096.0));
        let divisor=max(vec3i(1),abs(dir));
        let lo=(distance_q-extent)*8192/divisor;
        let hi=(distance_q+extent)*8192/divisor;
        if (max(max(lo.x,lo.y),lo.z)>=min(min(hi.x,hi.y),hi.z)) {return;}
    }
    let n=select(select(vec3f(0,0,1),UP,a.y>a.z),vec3f(1,0,0),a.x>max(a.y,a.z))*(-sign(rd));
    // Bevel the silhouette using a rounded shading normal.
    let p=ro+rd*near-c;
    let edge=min(0.06,min(min(r.x,r.y),r.z)*0.32);
    let bevel=sign(p)*max(abs(p)-r+edge,vec3f(0.0));
    let normal=normalize(n*0.018+bevel);
    record(hit,near,kind,normal,ao,clamp(0.5+0.5*p.y/r.y,0.0,1.0));
}
fn oval(hit:ptr<function,Surface>,ro:vec3f,rd:vec3f,c:vec3f,r:vec3f,kind:u32,ao:f32,local:f32) {
    let a=(ro-c)/r;
    let b=rd/r;
    let inv=1.0/dot(b,b);
    let mid=-dot(a,b)*inv;
    // The center projection can be hundreds of radii from the eye.
    // Use the small perpendicular residual directly; subtracting squared
    // depths would lose the sign of the discriminant at grazing angles.
    let perpendicular=a+mid*b;
    var margin=1.0-dot(perpendicular,perpendicular);
    // Only rays in a narrow tangent band need an integer coverage test.
    // Work in Q15 metres. Split the product to preserve the low bits of
    // the normalized Q15 ray without requiring a 64-bit shader integer.
    if(mid>0.0 && mid<150.0 && abs(margin)<0.003) {
        let direction=vec3i(rd*32768.0);
        let depth=i32(round(mid*2048.0))*16;
        let off=(direction*(depth>>8u)+((direction*(depth&255))>>vec3u(8)))>>vec3u(7);
        let rel=vec3i(round(ro*32768.0))-vec3i(round(c*32768.0))+off;
        let q=rel*4096/max(vec3i(1),vec3i(round(r*32768.0)));
        if(dot(q,q)>=16777216){return;}
        // Coverage is discrete, shading is continuous. Reusing the
        // quantized residual as a normal introduced bright contour steps.
        margin=max(margin,0.0001);
    }
    let d=margin*inv;
    if(d<=0.0) {return;}
    let t=mid-sqrt(d);
    let n=normalize((perpendicular-sqrt(d)*b)/r);
    // Blend intersecting pieces of a continuous fabric. At the seam
    // between the hood and the scarf two normals can point in opposite
    // directions at depths separated by less than a float step.
    let gap=(*hit).t-t;
    if(kind==10u && (*hit).kind==kind && t>0.02 && abs(gap)<0.003) {
        let weight=smoothstep(-0.003,0.003,gap);
        let blended=mix((*hit).n,n,weight);
        (*hit).n=blended*inverseSqrt(max(dot(blended,blended),1e-9));
        (*hit).ao=mix((*hit).ao,ao,weight);
        (*hit).local=mix((*hit).local,local,weight);
        (*hit).t=min((*hit).t,t);
        return;
    }
    record(hit,t,kind,n,ao,local);
}
// Watertight edge tests in the ray's dominant-axis plane. Project each
// shared vertex once. Floating cross products can drop a whole facet on
// one driver at a silhouette, even with a relaxed barycentric epsilon.
struct RockVertex { position:vec3f, projected:vec3i }
fn dominant(v:vec3i,axis:u32) -> vec3i {
    if(axis==0u){return v.yzx;}
    if(axis==1u){return v.zxy;}
    return v;
}
fn project_rock(p:vec3f,eye:vec3i,axis:u32,shear:vec2i,scale:f32) -> RockVertex {
    // Q10 metres along the coast and Q9 for the distant cliffs. The
    // route keeps relative depth within 64 / 128 m respectively. Both
    // Q14 slopes have magnitude <= 1, even near the screen edge.
    let v=dominant(vec3i(round(scale*p))-eye,axis);
    return RockVertex(p,vec3i(v.xy-((v.z*shear)>>vec2u(14)),v.z));
}
fn wedge(a:vec2i,b:vec2i) -> i32 {return a.x*b.y-a.y*b.x;}
fn stone_face(hit:ptr<function,Surface>,ray_depth:i32,scale:f32,
              a:RockVertex,b:RockVertex,c:RockVertex,kind:u32,shade:f32) {
    let x=a.projected; let y=b.projected; let z=c.projected;
    if(any(min(x.xy,min(y.xy,z.xy))>vec2i(0)) || any(max(x.xy,max(y.xy,z.xy))<vec2i(0))){return;}
    let w=vec3i(wedge(y.xy,z.xy),wedge(z.xy,x.xy),wedge(x.xy,y.xy));
    let low=min(w.x,min(w.y,w.z));
    let high=max(w.x,max(w.y,w.z));
    if(low<0 && high>0){return;}
    let areas=vec3u(abs(w));
    let total=areas.x+areas.y+areas.z;
    if(total==0u){return;}
    // Reduce the area before interpolating the depth differences, so a
    // shared edge and an equal-depth contact have the same winner across
    // backends. The largest generated cliff spans < 32 m per world axis.
    let shift=16u-min(16u,countLeadingZeros(total));
    let weights=vec3i(areas>>vec3u(shift));
    let denom=weights.x+weights.y+weights.z;
    let delta=(y.z-x.z)*weights.y+(z.z-x.z)*weights.z;
    let depth=x.z+delta/denom;
    let t=f32(depth)*32768.0/(f32(ray_depth)*scale);
    if(t<=0.02 || t>=(*hit).t+0.004){return;}
    let face=cross(b.position-a.position,c.position-a.position);
    let n=normalize(face)*select(-1.0,1.0,(low<0)==(ray_depth>0));
    let edge=f32(min(areas.x,min(areas.y,areas.z)))/f32(total);
    // Intersecting facets share a narrow bevel. A hard depth winner
    // would flip the normal when a driver fuses a multiply-add.
    let gap=(*hit).t-t;
    if(t>0.02 && (*hit).kind==kind && abs(gap)<0.004) {
        let weight=smoothstep(-0.004,0.004,gap);
        let blended=mix((*hit).n,n,weight);
        (*hit).n=blended*inverseSqrt(max(dot(blended,blended),1e-9));
        (*hit).ao=mix((*hit).ao,shade,weight);
        (*hit).local=mix((*hit).local,edge,weight);
        (*hit).t=min((*hit).t,t);
        return;
    }
    record(hit,t,kind,n,shade,edge);
}
fn basalt(hit:ptr<function,Surface>,ro:vec3f,rd:vec3f) {
    // The ring contains independent 4-triangle manifold meshlets. A seed
    // triangle ABC, then C introduces D; L/R chooses the next free edge;
    // E closes the remaining face. No general split stack is needed here.
    let dir=vec3i(rd*32768.0);
    let ar=abs(dir);
    let axis=select(select(2u,1u,ar.y>ar.z),0u,ar.x>max(ar.y,ar.z));
    let ray_dir=dominant(dir,axis);
    let shear=(ray_dir.xy*16384)/ray_dir.z;
    for(var i=0u;i<211u;i++) {
        let center=rock_pair(i,0u);
        let wh=rock_pair(i,1u);
        let dz=rock_pair(i,2u);
        let dist=center-ro.xz;
        let rad=max(wh.x,dz.x)*1.7;
        if(abs(dist.x*rd.z-dist.y*rd.x)>rad || dot(dist,rd.xz)>(*hit).t+rad) {continue;}
        let data=rock_code(i);
        let code=data&255u;
        let c=vec3f(center.x,-0.45,center.y);
        let side=vec3f(cos(dz.y),0.0,sin(dz.y))*wh.x;
        let out=vec3f(-sin(dz.y),0.0,cos(dz.y))*dz.x;
        let scale=select(1024.0,512.0,i>=144u);
        let eye=vec3i(round(ro*scale));
        let a=project_rock(c-1.15*side-out,eye,axis,shear,scale);
        let b=project_rock(c+1.15*side-out,eye,axis,shear,scale);
        let d=project_rock(c+1.5*out,eye,axis,shear,scale);
        let e=project_rock(c+UP*(wh.y+0.5)+0.35*side,eye,axis,shear,scale);
        let kind=select(2u,12u,i>=144u);
        let value=0.74+0.26*f32((data>>8u)&255u)/255.0;
        stone_face(hit,ray_dir.z,scale,a,d,b,kind,value);
        if ((code&64u)==0u) {stone_face(hit,ray_dir.z,scale,a,b,e,kind,value);}
        let left=(code>>3u)==6u;
        var first=a; var last=b;
        if(left){first=b; last=a;}
        stone_face(hit,ray_dir.z,scale,first,e,d,kind,value);
        if((code&7u)==7u) {stone_face(hit,ray_dir.z,scale,d,e,last,kind,value);}
    }
}
fn pine(hit:ptr<function,Surface>,ro:vec3f,rd:vec3f,base:vec3f,height:f32,tree:i32,gust:i32) {
    // Layered radial boughs on a vertical billboard facing the moving camera.
    // Project onto the eye-facing plane in Q10, keeping the high-frequency
    // needles on the same silhouette across multiply-add implementations.
    let axis=vec2i(round((ro.xz-base.xz)*1024.0));
    let direction=vec3i(rd*32768.0);
    let dist=i32(root_q(u32(dot(axis,axis))));
    let forward=-dot(direction.xz,axis)/dist;
    if(forward<=0){return;}
    let depth=(dist*32768)/forward;
    let t=f32(depth)/1024.0;
    if(t>(*hit).t+height*0.27){return;}
    let lateral=dot(direction.xz,vec2i(axis.y,-axis.x))/dist;
    if(abs(lateral)>forward){return;}
    let yq=i32(round((ro.y-base.y)*1024.0))+direction.y*depth/32768;
    let xq=lateral*depth/32768;
    // Q14 local coordinates, 8192 phase units per turn. Evaluate the
    // canopy cutout entirely in integers; lighting still uses smooth floats.
    let scale=i32(round(height*1024.0));
    let vy=yq*16384/scale;
    if(vy<0 || vy>16384){return;}
    let phase=tree*2263;
    let wavelet=wind_q(phase+i32(frame.time*2386.0)+vy*1760/16384)+gust;
    let bend=(wavelet*459/4096)*(vy*vy/16384)/16384;
    let vx=xq*16384/scale-bend;
    let ax=abs(vx);
    if(ax>4588){return;}
    let toward=normalize(vec3f(f32(axis.x),0.0,f32(axis.y)));
    let side=cross(UP,toward);
    let y=f32(vy)/16384.0;
    if(ax<246-192*vy/16384){record(hit,t,4u,toward,0.58,y);}
    let skirt=1802+868*wind_q(phase+vx*96482/16384)/4096
                  +524*wind_q(phase+2048+vx*251630/16384)/4096;
    if(vy<skirt){return;}
    let tier=vy*94/10+tree*28443+ax/2+5571*wind_q(phase+vy*12647/16384)/4096;
    let needles=3604*wind_q(phase+vx*160370/16384)/4096
               +1475*wind_q(phase+2048+vx*131359/4096)/4096;
    let ridge=(tier+needles)&16383;
    let taper=131+3850*(16384-vy)/16384;
    let fan=13763+2294*wind_q(phase+vy*29988/16384)/4096;
    let span=(taper*(16384-10650*ridge/16384)/16384)*fan/16384;
    let bottom=72*max(0,vy-1016)/100+1032*wind_q(phase+vx*48241/16384)/4096;
    if(ax>=min(span,bottom)){return;}
    let x=f32(vx)/16384.0;
    let radius=f32(span)/16384.0;
    let scallop=f32(ridge)/16384.0;
    let nz=sqrt(max(0.0,radius*radius-x*x));
    let n=normalize(side*x+toward*nz+UP*(radius*0.85));
    record(hit,t-nz*height,5u,n,0.44+0.53*scallop,fract(f32(tree)*1.736)+y*0.22);
}
// Periodic parabolic oscillator in Q12. A 4096-step half-cycle keeps
// blade coverage independent of the native shader sine approximation.
fn wind_q(phase:i32) -> i32 {
    let cycle=(phase&8191);
    let a=cycle&4095;
    let arc=(a*(4096-a))>>10u;
    return select(arc,-arc,cycle>=4096);
}
fn foliage(hit:ptr<function,Surface>,ro:vec3f,rd:vec3f,motion:vec2f) {
    for(var i=0u;i<22u;i++) {
        let side=select(-1.0,1.0,(i&1u)!=0u);
        let row=i/2u;
        let x=select(9.5+f32(row%2u),12.75,row>=5u);
        let z=select(8.0-5.25*f32(row),10.0-4.25*(f32(row)-5.0),row>=5u);
        let height=7782+2355*wind_q(i32(i)*2263)/4096+select(0,1126,row>=5u);
        pine(hit,ro,rd,vec3f(side*x,1.7,z),f32(height)/1024.0,i32(i),i32(motion.x*1024.0));
    }
    // Sibling patches from the cooker share a depth plane. If the first
    // fails its original bounds, try the second with the same projection.
    // Unequal depths and overlapping silhouettes retain the scalar order.
    for(var i=0u;i<128u;i++) {
        var root=patch_pair(i,0u);
        let t=(root.y-ro.z)/rd.z;
        let approx=ro+t*rd;
        let outside=t<0.02 || t>=(*hit).t || approx.y<1.99 || approx.y>3.11;
        if(outside || abs(approx.x-root.x)>1.01){
            if((i&1u)!=0u){continue;}
            let sibling=patch_pair(i+1u,0u);
            if(sibling.y!=root.y){continue;}
            i++;
            if(outside || abs(approx.x-sibling.x)>1.01){continue;}
            root=sibling;
        }
        // Project the high-frequency alpha cutout on a millimetre grid.
        // The camera and blade origins are within 64 m along the route.
        let origin=vec3i(round(1024.0*ro));
        let direction=vec3i(32768.0*rd);
        let delta=i32(round(1024.0*root.y))-origin.z;
        let p=(origin.xy+direction.xy*delta/direction.z)*4;
        // The projected point, Bernstein basis and cutout use Q12 metres
        // or fractions. Only the interpolated shading normal needs floats.
        let height=i32(round(patch_pair(i,7u).x*4096.0));
        let u=(p.y-8192)*4096/max(1,height);
        if(u<0 || u>4096){continue;}
        let s=4096-u;
        let uu=(u*u)>>12u;
        let ss=(s*s)>>12u;
        let b=vec4i(ss*s,3*u*ss,3*s*uu,uu*u)>>vec4u(12);
        var blade=vec4i(0);
        for(var j=0u;j<4u;j++) {
            let pos=patch_pair(i,2u*j)-root;
            let extent=patch_pair(i,2u*j+1u);
            blade+=b[j]*vec4i(round(vec4f(pos,extent)*4096.0));
        }
        blade=blade>>vec4u(12);
        let phase=i32(frame.time*3129.1135)+i32(root.y*1303.7973)+(blade.y+blade.z)*1304/4096;
        let sway=(((wind_q(phase)+i32(motion.x*1024.0))*uu)>>12u)*901/4096;
        let q=(p.x-i32(root.x*4096.0)-blade.x-sway)*4096/max(1,blade.w);
        let stripe=abs(((4*q+2867*u/4096)&4095)-2048);
        if(abs(q)<4096 && stripe<1925-1065*u/4096) {
            let v=f32(u)/4096.0;
            record(hit,t,11u,normalize(vec3f(f32(q)/4096.0,0.8,0.4)),0.56+0.44*v,v);
        }
    }
}

// Local +Z rotates onto the reconstructed swing.
fn joint(i:u32) -> vec4f {
    let swing=joint_swing(i)*2.0-1.0;
    let axis=normalize(vec3f(swing,1.0-abs(swing.x)-abs(swing.y)));
    let v=joint_pair(i,0u);
    let yz=joint_pair(i,1u);
    let pos=vec3f(v.y,yz);
    let twist=v.x;
    let dir=vec3f(cos(twist),sin(twist),0);
    let cross_axis=vec3f(-axis.y,axis.x,0);
    let tangent=dir+cross(cross_axis,dir)+cross(cross_axis,cross(cross_axis,dir))/(1.0+axis.z);
    return vec4f(pos+0.035*tangent,twist);
}
fn keeper(hit:ptr<function,Surface>,ro:vec3f,rd:vec3f,motion:vec2f) {
    let t=(hero().z-ro.z)/rd.z;
    let p=ro+t*rd-hero();
    if(abs(p.x)>1.65 || p.y< -0.6 || p.y>2.45 || t>(*hit).t+1.6) {return;}
    let pace=frame.time*8.4;
    let bob=0.025*sin(frame.time*2.3)+0.065*abs(sin(pace))*frame.drive;
    // Snap the two contributions before adding them. Rounding the sum
    // alone straddled a half-way value for a moving shoulder on WebGPU.
    let root=hero()+UP*(round(bob*16384.0)/16384.0);
    for(var i=0u;i<12u;i++){
        let side=select(-1.0,1.0,(i&1u)==1u);
        var center=round(joint(i).xyz*16384.0)/16384.0+root;
        var radius=vec3f(0.088,0.20,0.105);
        var kind=9u;
        if(i==0u){
            radius=vec3f(0.197,0.236,0.195);
            kind=10u;
        } else if(i==1u) {
            radius=vec3f(0.269,0.43,0.18);
        } else if(i<6u) {
            center.z-=round(0.145*side*sin(pace)*frame.drive*16384.0)/16384.0;
            if(i<4u){ radius=vec3f(0.15,0.15,0.185); kind=6u; }
        } else {
            let amount=f32((i-6u)/2u+1u)/3.0;
            center.z+=0.31*side*sin(pace)*frame.drive*amount;
            center.y+=max(0.0,cos(pace)*side)*0.11*frame.drive;
            radius=vec3f(0.10,0.234,0.136);
            if(i>=10u){radius=vec3f(0.116,0.144,0.205);center.y=2.125+max(0.0,cos(pace)*side)*frame.drive*0.12;}
        }
        oval(hit,ro,rd,center,radius,kind,0.86,f32(i));
    }
    // Leather gaiters close the joint at the ankle throughout the stride.
    for(var j=0u;j<2u;j++){
        let side=select(-1.0,1.0,j==1u);
        let ankle=hero()+vec3f(side*0.16,0.29,0.26*frame.drive*side*sin(pace));
        oval(hit,ro,rd,ankle,vec3f(0.097,0.207,0.12),9u,0.84,0.0);
        oval(hit,ro,rd,ankle+0.07*UP,vec3f(0.104,0.04,0.135),4u,0.87,0.0);
    }
    // Cowl, hammered gold clasp and swept scarf.
    oval(hit,ro,rd,root+vec3f(0,1.537,0.037),vec3f(0.29,0.091,0.236),10u,0.88,0.5);
    oval(hit,ro,rd,root+vec3f(0,1.469,0.258),vec3f(0.074,0.088,0.04),6u,1.0,0.5);
    // Biquadratic wind displacement grows toward the free hem. Each
    // cell interpolates four adjacent bone translations and twists.
    // Project the cape onto the same Q13 metre grid in both passes.
    // Along the keeper's view plane the eye is less than 7.8 m away.
    let direction=vec3i(rd*32768.0);
    let dz=i32(round((root.z-ro.z)*8192.0))+2540;
    let xy=vec2i(round((ro.xy-root.xy)*8192.0))+direction.xy*dz/direction.z;
    let rel=vec2f(xy)*(1.0/8192.0);
    let v=(1.46-rel.y)/1.05;
    let wind=sin(3.8*frame.time-3.4*v+motion.y*0.32)+motion.x*0.41;
    let u=(rel.x+(0.32+0.16*wind+0.21*frame.drive)*v*v)/(0.64+0.59*v)+0.5;
    if(v>=0.0 && v<=1.04 && u>=0.0 && u<=1.0){
        let uv=vec2f(u*7.0,min(v,1.0)*5.0);
        let ij=min(vec2u(uv),vec2u(6,4));
        let f=uv-vec2f(ij);
        let k=12u+ij.y*8u+ij.x;
        let q=mix(mix(joint(k),joint(k+1u),f.x),mix(joint(k+8u),joint(k+9u),f.x),f.y);
        let pleat=sin(26.0*u+wind+q.w*3.0);
        let hem=0.035*sin(13.0*u+2.3*frame.time)+0.025*pleat;
        let z=q.z+0.08*pleat+0.14*v*wind;
        let dist=(root.z+max(0.18,z)-ro.z)/rd.z;
        let n=normalize(vec3f(0.62*cos(26.0*u+wind),0.21+q.w,1.0));
        // A subpixel hem must not disappear on a contracted multiply-add.
        if(i32(round(v*8192.0))<8192+i32(round(hem*8192.0))) {
            let trim=min(min(u,1.0-u),abs(1.0+hem-v));
            let emblem=abs(abs(u-0.5)+0.8*abs(v-0.35)-0.145);
            // Continuous gold thread coverage avoids switching the whole
            // material at a one-bit difference in a subpixel boundary.
            let border=abs(trim-0.032)-0.014;
            let gold=1.0-smoothstep(-0.006,0.006,min(border,emblem-0.011));
            record(hit,dist,16u,n,0.76+0.16*pleat,gold);
        }
    }
}

fn fire(hit:ptr<function,Surface>,ro:vec3f,rd:vec3f,p:vec3f,i:u32) {
    let side=normalize(vec3f(-rd.z,0.0,rd.x));
    let t=dot(p.xz-ro.xz,rd.xz)/dot(rd.xz,rd.xz);
    let local=ro+rd*t-p;
    let h=0.63*flicker(i);
    let y=(local.y+0.236)/h;
    if(y<0.0 || y>1.0){return;}
    let phase=frame.time*8.0+f32(i)*1.9;
    let dx=dot(local,side)-y*y*(0.12*sin(phase+y*6.0)+0.088);
    let w=0.18*(1.0-y)*smoothstep(0.0,0.22,y);
    if(abs(dx)<w){
        record(hit,t,8u,-rd,1.0,y+0.55*abs(dx)/max(0.001,w));
    }
}

fn bronze_bell(hit:ptr<function,Surface>,ro:vec3f,rd:vec3f) {
    // Surface of revolution with flared skirt, crown, ribs and clapper.
    let c=vec3f(0.0,4.52,-11.91);
    let center=dot(c.xz-ro.xz,rd.xz)/dot(rd.xz,rd.xz);
    let radial=ro.xz+rd.xz*center-c.xz;
    let radius2=dot(radial,radial);
    if(radius2>2.1){return;}
    oval(hit,ro,rd,c+vec3f(0,-0.16,0),vec3f(0.16,0.25,0.16),6u,0.83,0.0);
    oval(hit,ro,rd,c+vec3f(0,2.64,0),vec3f(0.235,0.34,0.235),6u,0.89,0.0);
    var t=center-0.92;
    var y=0.0;
    for(var j=0u;j<4u;j++) {
        y=ro.y+rd.y*t-c.y;
        let r=0.82+0.46*exp(-3.1*max(0.0,y))+0.085*(1.0-smoothstep(0.13,0.17,y))-0.61*smoothstep(1.87,2.49,y);
        if(r*r<=radius2){return;}
        t=center-sqrt((r*r-radius2)/dot(rd.xz,rd.xz));
    }
    if(y>0.0 && y<2.49) {
        let radial_n=ro+t*rd-c;
        let slope=1.3*exp(-3.1*y)+smoothstep(1.87,2.4,y);
        let n=normalize(vec3f(radial_n.x,slope,radial_n.z));
        record(hit,t,13u,n,0.9,y);
    }
}
fn shrine(hit:ptr<function,Surface>,ro:vec3f,rd:vec3f) {
    // Basalt terraces, chipped stone plinth and pier.
    block(hit,ro,rd,vec3f(0,0.33,-4),vec3f(16,0.57,16),2u,0.68);
    block(hit,ro,rd,vec3f(0,1.18,-4),vec3f(13.5,0.34,15),2u,0.82);
    block(hit,ro,rd,vec3f(0,1.73,-4),vec3f(12,0.27,14),3u,0.88);
    block(hit,ro,rd,vec3f(0,1.8,18),vec3f(2,0.2,8),4u,0.94);
    for(var i=0u;i<16u;i++) {
        let p=torch(i);
        let side=sign(p.x);
        let row=i&7u;
        // Bracket and hooded oil brazier. The emitter moves with the flame.

        block(hit,ro,rd,p-1.23*UP,vec3f(0.071,0.96,0.071),4u,0.67);
        block(hit,ro,rd,p-0.27*UP,vec3f(0.196,0.065,0.196),6u,0.72);
        block(hit,ro,rd,p-0.39*UP,vec3f(0.116,0.055,0.116),6u,0.86);
        fire(hit,ro,rd,p,i);
        if(row<2u) {
            block(hit,ro,rd,p-UP*2.36,vec3f(0.157,1.24,0.157),4u,0.78);
            block(hit,ro,rd,p-UP*1.25,vec3f(0.165,0.068,0.165),6u,0.95);
        }else{
            let c=vec3f(6.2*side,2.0,p.z);
            let h=3.6-select(0.0,1.18,i==4u || i==13u);
            block(hit,ro,rd,c+UP*0.195,vec3f(0.79,0.195,0.79),3u,0.71);
            block(hit,ro,rd,c+UP*(h*0.5),vec3f(0.55,h*0.5,0.55),3u,0.92);
            block(hit,ro,rd,c+UP*(h-0.21),vec3f(0.64,0.082,0.64),6u,0.76);
            block(hit,ro,rd,c+UP*h,vec3f(0.76,0.12,0.76),3u,0.89);
        }
    }
    // Broken lintels, guardians and the bell sanctuary.
    for (var j=0u;j<2u;j++) {
        let side=select(-1.0,1.0,j==1u);
        block(hit,ro,rd,vec3f(6.2*side,5.94,7.0),vec3f(0.61,0.214,2.55),3u,0.79);
        block(hit,ro,rd,vec3f(3.65*side,5.38,-10.7),vec3f(0.49,3.38,0.49),7u,0.86);
        block(hit,ro,rd,vec3f(3.65*side,3.0,-10.7),vec3f(0.71,1.0,0.71),3u,0.79);
        block(hit,ro,rd,vec3f(3.65*side,8.35,-10.7),vec3f(0.74,0.19,0.74),6u,0.87);
        block(hit,ro,rd,vec3f(2.18*side,5.2,-12.4),vec3f(0.22,3.2,0.22),4u,0.61);
    }
    block(hit,ro,rd,vec3f(0,4,-14),vec3f(6.5,2,0.5),3u,0.66);
    block(hit,ro,rd,vec3f(0,7.83,-10.7),vec3f(5.7,0.19,0.41),7u,0.85);
    block(hit,ro,rd,vec3f(0,8.87,-10.7),vec3f(6.33,0.26,0.60),4u,0.78);
    block(hit,ro,rd,vec3f(0,6.47,-12),vec3f(0.11,1.97,0.11),6u,0.68);
    bronze_bell(hit,ro,rd);
    // Swept eaves use an analytic rising profile. Tile strips shade against
    // the local slope instead of inheriting a flat billboard normal.
    for(var j=0u;j<3u;j++){
        let scale=1.0-0.25*f32(j);
        let t=(-10.0-2.4*f32(j)-ro.z)/rd.z;
        let p=ro+t*rd;
        let u=abs(p.x)/(7.8*scale);
        let y=(p.y-9.08-1.85*f32(j))/scale;
        let eave=1.37*u*u*u;
        let top=2.50-2.30*u+1.31*u*u;
        if(u<1.0 && y>eave && y<top) {
            let edge=(y-eave)/(top-eave);
            let n=normalize(vec3f(0.31*sign(p.x),0.68,1.0));
            record(hit,t,select(14u,6u,edge<0.099),n,0.98,edge);
        }
        if(j<2u){
            let height=10.02+1.85*f32(j);
            block(hit,ro,rd,vec3f(0,height,-14.3),vec3f(3.6*scale,1.26,1.16),7u,0.63);
            block(hit,ro,rd,vec3f(0,height+0.81,-14.3),vec3f(3.48*scale,0.32,1.21),15u,0.97);
        }
        for(var end=0u;end<2u;end++){
            let x=7.28*scale*select(-1.0,1.0,end==1u);
            let drop=vec3f(x,9.08+1.85*f32(j)+scale*0.74,-10.0-2.4*f32(j));
            block(hit,ro,rd,drop,vec3f(0.03,0.51*scale,0.03),6u,0.84);
            oval(hit,ro,rd,drop-UP*(0.57*scale),vec3f(0.124,0.223,0.124)*scale,6u,1.0,0.0);
        }
    }
    block(hit,ro,rd,vec3f(0,14.65,-14.6),vec3f(0.09,1.38,0.09),6u,1.0);
    oval(hit,ro,rd,vec3f(0,15.06,-14.6),vec3f(0.32,0.38,0.32),6u,1.0,0.0);
}

fn trace_scene(pixel:vec2u,motion:vec2f) -> Hit {
    let ro=camera();
    let rd=ray(pixel);
    var hit=Surface(148.0,0u,UP,1.0,0.0);
    if(rd.y< -0.001){
        let t=(0.4-ro.y)/rd.y;
        // Keep the exact nearest-hit and tie rules. Only rock faces of
        // the same kind blend attributes, so no occluder uses sea normals.
        record(&hit,t,1u,UP,1.0,0.0);
    }
    shrine(&hit,ro,rd);
    basalt(&hit,ro,rd);
    foliage(&hit,ro,rd,motion);
    keeper(&hit,ro,rd,motion);
    if(hit.kind==1u){
        let p=(ro+hit.t*rd).xz;
        let a=swell(p*vec2f(2.6,1.3));
        let b=swell(p*vec2f(6.7,4.8)+vec2f(0.37*frame.time,1.25));
        let jitter=vec2f(0.37*sin(p.y*3.9+frame.time),0.42*cos(p.x*2.25+1.7*frame.time));
        let high=swell(p*vec2f(8.2,11.9)+jitter);
        let d=a.yz+0.47*b.yz+0.42*high.yz;
        hit.n=normalize(vec3f(-1.62*d.x,1.0,-2.57*d.y));
        hit.local=a.x+0.3*b.x;
    }
    return Hit(vec4f(ro+rd*hit.t,f32(hit.kind)),vec4f(hit.n,hit.ao),vec4f(rd,hit.local));
}
