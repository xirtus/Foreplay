//! Scene systems (`src/scene/*.js` upstream).
pub mod atmosphere;
pub mod sky;
pub mod noise;
pub mod island_height;
pub mod floater_shadow;
pub mod terrain;
// ---- uw2-props begin
pub mod js_math;
pub mod groves;
pub mod groves_live; // uw5-canopy
pub mod pebbles;
pub mod wrack;
pub mod intertidal;
pub mod reef;
pub mod reef_visibility;
pub mod shoal;
pub mod shoal_live; // uw4-live
pub mod gulls;
// ---- uw2-props end
pub mod floater_meshes;
pub mod jet_ski_mesh;
pub mod floaters;
pub mod routes;
pub mod navigation;
pub mod jet_ski_finish;
pub mod water_visibility;
pub mod contact; // uw5-rocks
