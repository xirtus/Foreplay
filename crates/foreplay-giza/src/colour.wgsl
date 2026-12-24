    { let own = lie(x, max(px, .5)); let wet = smoothstep(-.35, .5, own.silt + (grainy(x, 23., px).x - .5) * .8);
      // limestone of the plateau: pale and yellow, not rust
      let lime = mix(vec3f(.50, .395, .265), vec3f(.385, .285, .180), grainy(x, 31., px).y) * (.72 + .5 * grainy(x, 3.1, px).z); c = mix(c, lime, bare * .72);
      if (wet > 0.) { let f = fields(x, max(px, long * .6)); c = mix(c, f.c, wet); s = mix(s, h.yz + f.s, wet); let shore = own.h.x - realm.river.y; c *= mix(1., .55, smoothstep(.5, .05, shore) * wet); } }
