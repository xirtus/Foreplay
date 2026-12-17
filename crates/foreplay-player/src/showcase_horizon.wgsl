// SPDX-License-Identifier: MPL-2.0
// Golden coast. All coordinates below are world rays or world metres.
// Colors are display-referred, as expected by output_color in showcase_scene.
struct HsLight {
    high: vec3f,
    low: vec3f,
    glow: vec3f,
    deep: vec3f,
    crest: vec3f,
}
fn hs_light(mode: f32) -> HsLight {
    if mode < 1.5 {
        return HsLight(vec3f(0.23,0.36,0.60),vec3f(1.0,0.72,0.51),vec3f(1.0,0.58,0.27),
            vec3f(0.05,0.22,0.29),vec3f(0.19,0.56,0.53));
    }
    if mode < 2.5 {
        return HsLight(vec3f(0.055,0.32,0.63),vec3f(0.99,0.84,0.66),vec3f(1.0,0.72,0.39),
            vec3f(0.015,0.24,0.34),vec3f(0.065,0.62,0.65));
    }
    if mode < 3.5 {
        return HsLight(vec3f(0.21,0.32,0.62),vec3f(1.0,0.68,0.52),vec3f(1.0,0.55,0.28),
            vec3f(0.03,0.20,0.32),vec3f(0.085,0.58,0.63));
    }
    return HsLight(vec3f(0.08,0.30,0.62),vec3f(0.94,0.82,0.75),vec3f(1.0,0.74,0.46),
        vec3f(0.02,0.22,0.35),vec3f(0.08,0.62,0.64));
}

// A shallow curved cloud deck avoids the texture singularity of a plane at
// the horizon. The sunward density sample lights the rims of rising cumulus.
fn hs_sky(d: vec3f, sun: vec3f, light: HsLight, px: f32) -> vec3f {
    let y = max(0.0,d.y);
    let separation = length(sun-d);
    let glow = exp(-3.35*separation);
    let blue = vec3f(0.43,0.67,0.84);
    let upper = mix(blue,light.high,1.0-exp(-3.4*y));
    var sky = mix(light.low,upper,1.0-exp(-11.5*y));
    sky += light.glow*(0.33*glow+0.35*exp(-13.0*separation));
    let sun_edge = 1.0-smoothstep(0.014-px,0.014+px,separation);
    sky = mix(sky,vec3f(1.0,1.0,0.91),sun_edge);

    let wind = vec2f(-0.016,0.005)*frame.eye.w;
    let layer = 1.0/(y+sqrt(y*y+0.048));
    let p = d.xz*layer + frame.eye.xz*0.00030;
    let streak = p*vec2f(1.13,4.8)+wind*0.76;
    let veil = noise(streak)*0.66+noise(streak*2.09)*0.34;
    sky = mix(sky,vec3f(1.,0.93,0.84),0.32*smoothstep(0.42,0.83,veil));

    let scale = 2.18;
    let q = (p+wind)*scale+vec2f(7.26,3.51)*frame.horizon.w;
    let offset = vec2f(0.115,-0.155)-0.09*sun.xz;
    let coarse = noise(q);
    let warped = q*2.17+coarse*0.71;
    let medium = noise(warped);
    let fine = noise(warped*2.23+medium*0.32);
    let deck_px = px*layer*scale/sqrt(y*y+0.048);
    let edge = mix(noise(warped*4.86+wind),0.5,smoothstep(0.36,1.1,deck_px*10.5));
    let body = 0.46*coarse+0.28*medium+0.17*fine+0.09*edge;
    let shade = 0.65*noise(q+offset)+0.35*noise(warped+2.1*offset);
    let rim = clamp(0.46+3.6*(body-shade)+0.36*(fine-0.5),0.0,1.0);
    let cover = smoothstep(0.459,0.595,body)*smoothstep(0.008,0.079,y);
    let base = mix(vec3f(0.48,0.52,0.65),light.low,0.25+0.41*glow);
    let bright = mix(vec3f(1.0,0.97,0.90),vec3f(1.0,0.83,0.57),glow);
    let bounce = 0.31*glow*(1.0-smoothstep(0.47,0.65,body));
    return mix(sky,mix(base,bright,rim)+bounce*light.glow,cover*(0.95-0.76*sun_edge));
}

// Samples on successively closer cylinders give the headlands parallax,
// continuous around the full azimuth. The elevated flight camera can see
// different waterlines at the foot of each ridge.
fn hs_land(background: vec3f, bearing: vec2f, elevation: f32, altitude: f32,
           haze: vec3f, sunset: f32, px: f32) -> vec3f {
    var rgb = background;
    let flight = frame.horizon.w > 3.5;
    let scale = select(1.0,1.62,flight);
    let saddle = 1.0-0.66*sunset;
    for(var k=0; k<3; k++) {
        let layer = f32(k);
        let range = (5900.-layer*2250.)*scale;
        let base = -altitude/range;
        if elevation < base-px {continue;}
        let p = (bearing+frame.eye.xz/range)*(5.1+layer*2.3)+vec2f(13.4,21.7)*layer+frame.horizon.w*vec2f(1.83,0.92);
        let basin = noise(p);
        let r = 1.-abs(2.*noise(p*2.18+basin*0.37)-1.);
        let spine = 0.61*basin+0.16*r+0.12*noise(p*5.4)+0.068*noise(p*13.8)+0.042*noise(p*31.);
        let amplitude = (0.143-0.028*layer)*select(1.,1.40,flight);
        let ridge = base+amplitude*(spine-0.09-0.115*layer)*saddle;
        if elevation > ridge+px || ridge<=base {continue;}
        let slope = (ridge-elevation)/amplitude;
        let q = p*vec2f(5.4,4.0)+vec2f(1.7,0.6)*slope;
        let rock = noise(q)*0.67+noise(q*2.57)*0.33;
        let terrace = noise(vec2f(rock*7.2,(elevation-base)*109.+basin*9.5+2.6*r));
        let relief = smoothstep(0.28,0.74,0.68*rock+0.32*terrace);
        let shade = mix(vec3f(0.10,0.22,0.32),vec3f(0.24,0.40,0.39),layer*0.50);
        let side = mix(shade*0.66,shade+vec3f(0.19,0.12,0.045),relief);
        let mist = exp(-max(0.,elevation-base)*72.);
        let opacity = (0.32+0.26*layer)*(1.-0.40*mist);
        let coverage = smoothstep(base-px,base+px,elevation)*(1.-smoothstep(ridge-px,ridge+px,elevation));
        rgb = mix(rgb,mix(mix(haze,vec3f(0.50,0.64,0.79),0.60-0.51*sunset),side,opacity),coverage);
    }
    return rgb;
}

// Deep-water dispersion omega = sqrt(g*k). A pixel at low incidence spans
// a long ellipse on the sea. Dampen its unresolved waves in phase space
// before computing the surface normal, keeping the broad specular response.
fn hs_train(p: vec2f, dx: vec2f, dz: vec2f, k: vec4f, x: vec4f, z: vec4f,
            steepness: vec4f, phase: vec4f) -> vec3f {
    let kx = x*k;
    let kz = z*k;
    let coverage = max(abs(dx.x*kx+dx.y*kz),abs(dz.x*kx+dz.y*kz));
    let weight = steepness*(1.-smoothstep(vec4f(0.57),vec4f(2.65),coverage));
    let angle = kx*p.x+kz*p.y-sqrt(9.81*k)*frame.eye.w+phase;
    let gradient = weight*cos(angle);
    return vec3f(dot(gradient,x),dot(gradient,z),dot(weight/k,sin(angle)));
}

fn hs_ocean(d: vec3f, dx: vec3f, dy: vec3f, sun: vec3f, light: HsLight,
            distance_m: f32, haze: vec3f) -> vec3f {
    let down = max(0.001,-d.y);
    let surface = frame.eye.xz+d.xz*distance_m;
    let a = (dx.xz+d.xz*(dx.y/down))*distance_m;
    let b = (dy.xz+d.xz*(dy.y/down))*distance_m;
    // Slow refraction by currents breaks up perfectly periodic wave fronts.
    let footprint = max(length(a),length(b));
    let current = surface*0.18-vec2f(0.063,0.031)*frame.eye.w;
    let gyre=surface*.049+frame.eye.w*vec2f(.012,-.03);
    let drift=vec2f(noise(gyre),noise(gyre.yx+9.5))-.5;
    let flow = drift*2.05+(vec2f(noise(current+drift),noise(current.yx*1.52+32.))-0.5)
        *(1.-smoothstep(0.75,3.0,footprint));
    let swell = hs_train(surface+1.48*flow,a,b,
        vec4f(0.68,1.13,2.09,3.22),vec4f(0.62,-0.74,0.49,-0.12),vec4f(0.784,0.673,0.872,0.993),
        vec4f(0.061,0.066,0.046,0.035),vec4f(0.,2.6,4.5,1.3));
    // First-order parallax of the capillary detail on the longer waves.
    let p = surface+flow-d.xz*swell.z/max(0.25,down);
    let ripples = hs_train(p,a,b,
        vec4f(5.54,9.37,17.75,31.1),vec4f(-0.63,0.19,0.87,-0.43),vec4f(0.777,0.982,0.493,0.903),
        vec4f(0.050,0.046,0.027,0.021),vec4f(2.7,0.4,4.1,1.9));
    let texture_p = (p+0.33*flow)*vec2f(2.9,4.1)-frame.eye.w*vec2f(0.51,1.6);
    let air = (vec2f(noise(texture_p),noise(texture_p*1.77+4.))-0.5)
        *(1.-smoothstep(0.028,0.32,footprint));
    let slope = swell.xy+ripples.xy+air*0.099;
    let n = normalize(vec3f(-slope.x,1.,-slope.y));
    let cos_view = clamp(dot(-d,n),0.,1.);
    let fresnel = 0.022+0.978*pow(1.-cos_view,5.);
    let reflected = reflect(d,n);
    let sky = mix(haze,light.high,1.-exp(-3.7*abs(reflected.y)));
    let energy = clamp(0.28+swell.z*.75+0.32*dot(n,sun)+0.52*slope.y+0.25*drift.x+0.17*flow.y,0.,1.);
    var sea = mix(light.deep,light.crest,energy);
    sea = mix(sea,sky,0.78*fresnel);
    let light_delta = reflected-sun;
    let angle2 = dot(light_delta,light_delta);
    let rough = clamp(footprint*0.16,0.,1.);
    let glint = exp(-angle2/(0.0016+0.019*rough)) / (1.+5.*rough);
    let sheen = exp(-angle2*19.);
    sea += (vec3f(1.0,0.94,0.69)*glint*1.95+light.glow*sheen*0.43)*(0.65+fresnel);
    let crest = smoothstep(0.104,0.18,swell.z+2.6*ripples.z);
    let breakers=conditions(surface+flow*.51).b;
    let surf=smoothstep(.31,.88,breakers+swell.z*1.95+air.x*.55);
    let foam = max(crest*smoothstep(0.40,0.78,0.50+air.x+0.52*air.y),surf);
    sea=mix(sea,light.crest,.38*breakers);
    sea = mix(sea,vec3f(0.83,0.97,0.94),foam*(1.-rough)*0.8);
    return mix(sea,haze,1.-exp(-distance_m*0.0013));
}

// Derivatives must be evaluated before sky and water rays diverge.
fn horizon_scene(d: vec3f) -> vec3f {
    let dx = dpdx(d);
    let dy = dpdy(d);
    let px = max(0.00015,max(length(dx),length(dy)));
    let light = hs_light(frame.horizon.w);
    let sun = normalize(frame.sun.xyz);
    let altitude = max(0.05,frame.eye.y+1.45);
    let bearing = d.xz/max(0.0001,length(d.xz));
    let sunset = exp(-6.4*length(bearing-sun.xz/max(0.001,length(sun.xz))));
    let haze = light.low+light.glow*0.25*sunset;
    var rgb = haze;
    if d.y >= 0.0 {
        rgb = hs_sky(d,sun,light,px);
    } else {
        rgb = hs_ocean(d,dx,dy,sun,light,altitude/max(0.0001,-d.y),haze);
    }
    if d.y<0. && d.y > -0.089 {
        let shimmer = noise(bearing*53.+vec2f(-frame.eye.w*0.7,d.y*395.));
        let mirrored = max(0.,-1.22*d.y+(shimmer-0.5)*0.059);
        let cliffs = hs_land(rgb,bearing,mirrored,altitude,haze,sunset,px*2.);
        rgb = mix(rgb,cliffs,0.54*(1.-smoothstep(0.0,0.089,-d.y)));
    }
    if d.y > -altitude/1200.-px && d.y < 0.42 {
        rgb = hs_land(rgb,bearing,d.y,altitude,haze,sunset,px);
    }
    return clamp(rgb,vec3f(0.),vec3f(1.));
}
