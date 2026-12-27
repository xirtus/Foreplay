# puts the helpers for looking in (on) or takes them out (off)
cd /home/user/foreplay
if [ $1 = on ]; then
echo 'impl Attire { pub fn hem(&self, k: usize, i: u32) -> f32 { self.ready.hem_of(k, i) } }' >> crates/foreplay-people/src/attire.rs
echo 'impl Ready { pub fn hem_of(&self, k: usize, i: u32) -> f32 { let c = &self.cloths[k]; c.hem[c.holds[i as usize].0[0] as usize] } }' >> crates/foreplay-people/src/ready.rs
else sed -i '/impl Attire { pub fn hem(/d' crates/foreplay-people/src/attire.rs; sed -i '/impl Ready { pub fn hem_of(/d' crates/foreplay-people/src/ready.rs; fi
