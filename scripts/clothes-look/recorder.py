# puts the recorder in (on) or out (off) of attire.rs
import sys
F='/home/user/foreplay/crates/foreplay-people/src/attire.rs'; s=open(F).read()
a="        self.mats.clear();\n        self.mats.extend_from_slice(mats);\n"
R="""            if let Ok(dir) = std::env::var("SGDUMP") {
                use std::io::Write;
                let mut b: Vec<u8> = dt.to_le_bytes().to_vec();
                mats.iter().flatten().flatten().for_each(|x| b.extend(x.to_le_bytes()));
                skin.iter().flatten().for_each(|x| b.extend(x.to_le_bytes()));
                let n = self.ready.cloths.iter().map(|c| c.rest.len()).sum::<usize>();
                std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/r_{}_{n}", skin.len())).unwrap().write_all(&b).unwrap();
            }
"""
if sys.argv[1]=='on':
    assert s.count(a)==1; s=s.replace(a,R+a)
else: s=s.replace(R,'')
open(F,'w').write(s)
