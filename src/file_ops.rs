use serde_json::to_writer;
use serde::Serialize;

use std::fs::{create_dir_all, File};
use std::io::{BufWriter, BufRead, BufReader};
use std::path::Path;

use satkit::TLE;
use satkit::Instant;

/// Load TLEs from a file in 3-line format (name, line1, line2)
pub fn load_tles_from_file<P: AsRef<Path>>(path: P) -> Vec<TLE> {
    let file = File::open(path).expect("Failed to open TLE file");
    let reader = BufReader::new(file);
    let lines: Vec<String> = reader.lines().map_while(Result::ok).collect();

    let mut tles = Vec::new();
    let mut i = 0;
    while i + 2 < lines.len() {
        let name = lines[i].trim().to_string();
        let line1 = &lines[i + 1];
        let line2 = &lines[i + 2];
        if let Ok(tle) = TLE::load_3line(&name, line1, line2) {
            tles.push(tle);
        }
        i += 3;
    }

    tles
}

/// Write visibility JSON for a given timestamp
pub fn write_visibility_to_json<T: Serialize>(
    timestamp: &Instant,
    visibility: &T,
    output_dir: &str,
) -> std::io::Result<()> {
    create_dir_all(output_dir)?;
    let filename = format!("{}/{}.json", output_dir, timestamp.as_unixtime());
    let file = File::create(&filename)?;
    let writer = BufWriter::new(file);
    to_writer(writer, visibility)?;
    Ok(())
}