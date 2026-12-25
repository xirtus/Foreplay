//! On its own, as a program has one book.

use bevy_math::DVec3;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_riviera::bake::{LightBook, bake, set_book};
use std::collections::HashMap;
use std::sync::Mutex;

#[derive(Default)]
struct Book(Mutex<(HashMap<u64, Vec<f32>>, usize)>);

struct Handle(&'static Book);

impl LightBook for Handle {
    fn find(&self, name: u64) -> Option<Vec<f32>> {
        let mut b = self.0.0.lock().unwrap();
        let found = b.0.get(&name).cloned();
        b.1 += usize::from(found.is_some());
        found
    }
    fn keep(&self, name: u64, light: Vec<f32>) {
        self.0.0.lock().unwrap().0.insert(name, light);
    }
}

#[test]
fn a_book_gives_back_the_light_of_the_same_shape_only() {
    let model = |tall: f64| {
        let mut m = BuildingModel::default();
        m.block(DVec3::new(-1.0, 0.0, -1.0), DVec3::new(1.0, 0.2, 1.0), 0.01, Stuff::Limestone);
        m.block(DVec3::new(-0.2, 0.2, -0.2), DVec3::new(0.2, tall, 0.2), 0.01, Stuff::Limestone);
        m
    };
    let book: &'static Book = Box::leak(Box::default());
    let found = || book.0.lock().unwrap().1;
    let without = bake(&model(1.2), 1.0);
    set_book(Box::new(Handle(book)));
    assert_eq!(bake(&model(1.2), 1.0), without);
    assert_eq!(found(), 0);
    assert_eq!(bake(&model(1.2), 1.0), without);
    assert_eq!(found(), 1);
    // another shape or another reach is another light
    let _ = (bake(&model(1.3), 1.0), bake(&model(1.2), 0.9));
    assert_eq!(found(), 1);
}
