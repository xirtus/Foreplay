// SPDX-License-Identifier: MPL-2.0
//! Mirrors AC_CH_Vendor::Calculate Sell Cost Of Single Item, including the
//! seller-inventory switch, per-unit rounding and the minimum condition.
//! See scripts/ue_hyper_market.py for the authenticated graph and defaults.
use super::*;
use foreplay_rpg::hyper_items::play::TradeRate;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rates {
    version: u8,
    property_sha256: String,
    buy: f64,
    sell: f64,
    floor: f64,
}

#[derive(Debug, Default)]
pub(super) struct Market {
    rates: Option<Rates>,
    source: u64,
    suspended: bool,
}

impl Market {
    pub(super) fn load(root: &Path, properties: &str) -> Result<Self, String> {
        match root.join("market.json").symlink_metadata() {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.to_string()),
            _ => (),
        }
        let raw = read(root, "market.json")?;
        let r: Rates = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        if r.version != 1
            || r.property_sha256 != properties
            || (r.buy, r.sell, r.floor) != (1.5, 0.75, 0.05)
        {
            return Err("Unexpected merchant quote revision".into());
        }
        Ok(Self {
            rates: Some(r),
            source: social::mix(0xcbf29ce484222325, raw.as_bytes()),
            suspended: false,
        })
    }
}

impl PlayState {
    pub(crate) fn market_source(&self) -> u64 {
        self.market.source
    }

    pub(crate) fn suspend_market(&mut self, suspended: bool) {
        self.market.suspended = suspended;
    }

    pub(crate) fn market_active(&self) -> bool {
        !self.market.suspended && self.market.rates.is_some()
    }

    pub(super) fn trade_rate(&self, id: &str, sell: bool) -> TradeRate {
        let Some(r) = self
            .market
            .rates
            .as_ref()
            .filter(|_| !self.market.suspended)
        else {
            return TradeRate::BASE;
        };
        // Merchant inventory does not decay. Equipment wear has no slot
        // clock here, so only actual tracked perishable stacks depreciate.
        let condition = if sell && self.book.items[id].durable {
            self.food.carried_condition(id)
        } else {
            1.0
        };
        TradeRate::new(if sell { r.sell } else { r.buy }, condition, r.floor)
            .expect("verified terms and bounded age")
    }

    /// Caller has already selected an offer from the corresponding side.
    pub(super) fn unit_price(&self, id: &str, sell: bool) -> u32 {
        let base = self.book.items[id].trade[if sell { "sell" } else { "buy" }].quantity;
        self.trade_rate(id, sell).unit(base)
    }
}
