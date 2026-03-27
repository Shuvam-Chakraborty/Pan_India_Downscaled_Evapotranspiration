// ============================================================================
// USER CONFIGURATION — Edit these before running
// ============================================================================
// Batch control: change AEZ number (1–19) and re-run for each AEZ
var TARGET_AEZ_NUM = 1;         // ← UPDATE: Enter AEZ number (1 to 19)
var TARGET_YEARS   = [2016, 2017, 2018, 2019, 2020, 2021, 2022]; // ← UPDATE if needed

// Input: GEE asset created by Script 2 (2_Pan_India_AEZ_Tiles_Boundary_Extraction.js)
var MASKED_TILES_ASSET = "projects/shuvamdownscalinget/assets/pan_india_aez_training_tiles_masked"; // ← UPDATE to your GEE project path

// Output: Google Drive folder where exported CSVs will be saved
// All CSVs land here flat — Script 4 (Colab) will reorganize them into the hierarchy
var DRIVE_FOLDER = 'Pan_India_Raw_Downloads'; // ← UPDATE if you want a different folder name
// ============================================================================

// 2. ASSETS & SETUP
var masked_tiles = ee.FeatureCollection(MASKED_TILES_ASSET);
var aez_name     = 'AEZ_' + TARGET_AEZ_NUM;
var aez_subset   = masked_tiles.filter(ee.Filter.eq('aez_group', aez_name));

var seasons = [1, 2, 3]; 
var seasonNames       = { 1: 'season1', 2: 'season2', 3: 'season3' };
var seasonStartMonths = { 1: 3, 2: 7, 3: 11 };

var modis   = ee.ImageCollection("MODIS/006/MOD16A2");
var landsat = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2");
var gldas   = ee.ImageCollection("NASA/GLDAS/V021/NOAH/G025/T3H");
var proj    = modis.first().projection();

// 3. FEATURE CALCULATION (Strict Paper Methodology)
var calculateLandsatIndices = function(img) {
  var ndvi   = img.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI');
  var savi   = img.expression('((NIR - R) / (NIR + R + 0.5)) * 1.5', {'NIR': img.select('SR_B5'), 'R': img.select('SR_B4')}).rename('SAVI');
  var msavi  = img.expression('(2 * NIR + 1 - sqrt(pow((2 * NIR + 1), 2) - 8 * (NIR - R))) / 2', {'NIR': img.select('SR_B5'), 'R': img.select('SR_B4')}).rename('MSAVI');
  var ndbi   = img.normalizedDifference(['SR_B6', 'SR_B5']).rename('NDBI');
  var ndwi   = img.normalizedDifference(['SR_B3', 'SR_B5']).rename('NDWI');
  var ndmi   = img.normalizedDifference(['SR_B5', 'SR_B6']).rename('NDMI');
  var ndii   = img.normalizedDifference(['SR_B5', 'SR_B7']).rename('NDIIB7');
  var albedo = img.expression('((0.356 * B1) + (0.130 * B2) + (0.373 * B3) + (0.085 * B4) + (0.072 * B5) - 0.018) / 1.016', 
    {'B1': img.select('SR_B1'), 'B2': img.select('SR_B2'), 'B3': img.select('SR_B3'), 'B4': img.select('SR_B4'), 'B5': img.select('SR_B5')}).rename('Albedo');
  var lst    = img.expression('K1 * BT + K2', {'BT': img.select('ST_B10'), 'K1': 0.00341802, 'K2': 149.0}).rename('LST');
  return img.addBands([ndvi, savi, msavi, ndbi, ndwi, ndmi, ndii, albedo, lst]);
};

// 4. MAIN BATCH PROCESSING LOOP
var tileList = aez_subset.toList(aez_subset.size());
var numTiles = aez_subset.size().getInfo();

print('Batch Setup for ' + aez_name + ' | Tiles to process: ' + numTiles);

for (var i = 0; i < numTiles; i++) {
  var current_tile = ee.Feature(tileList.get(i));
  var geom         = current_tile.geometry();
  var tile_num     = current_tile.get('tile_num').getInfo();

  TARGET_YEARS.forEach(function(year) {
    seasons.forEach(function(season) {
      var start = ee.Date.fromYMD(year, seasonStartMonths[season], 1);
      var end   = start.advance(4, 'month');

      // Filter Landsat (< 15% Cloud Cover)
      var ls_season = landsat.filterBounds(geom).filterDate(start, end).filter(ee.Filter.lt('CLOUD_COVER', 15));
      
      var seasonSamples = ls_season.map(function(ls_img) {
        var ls_date      = ls_img.date();
        var modis_matched = modis.filterBounds(geom).filterDate(ls_date.advance(-8, 'day'), ls_date.advance(1, 'day')).select('ET');
        
        return ee.FeatureCollection(ee.Algorithms.If(modis_matched.size().gt(0), (function() {
          var etTarget = modis_matched.sort('system:time_start', false).first().divide(8).reproject({crs: proj, scale: 500});
          var ls_indices = calculateLandsatIndices(ls_img);
          var ls_500     = ls_indices.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024}).reproject({crs: proj, scale: 500});
          var clim       = gldas.filterBounds(geom).filterDate(ls_date.advance(-12, 'hour'), ls_date.advance(12, 'hour')).mean().resample('bilinear').reproject({crs: proj, scale: 500});
          
          return ee.Image.cat([ls_500, clim, etTarget]).sample({
            region: geom, 
            scale: 500, 
            numPixels: 200, 
            seed: 42, 
            geometries: false
          });
        })(), ee.FeatureCollection([])));
      });

      var finalCollection = ee.FeatureCollection(seasonSamples.flatten()).filter(ee.Filter.notNull(['ET', 'NDVI']));

      // Constructing Path-Encoded Name: PanIndia-AEZ{num}-{Year}-Tile{id}-{internalName}
      var internalName = 'aez' + TARGET_AEZ_NUM + '_tile' + tile_num + '_' + year + '_' + seasonNames[season];
      var fileName     = 'PanIndia-AEZ' + TARGET_AEZ_NUM + '-' + year + '-Tile' + tile_num + '-' + internalName;

      // OUTPUT: CSV files exported to Google Drive → DRIVE_FOLDER defined in USER CONFIGURATION
      Export.table.toDrive({
        collection: finalCollection,
        description: fileName,
        folder: DRIVE_FOLDER,
        fileNamePrefix: fileName,
        fileFormat: 'CSV'
      });
    });
  });
}