# ============================================================================
# Project Structure Setup Script
# Run this as Administrator in PowerShell
# ============================================================================

Write-Host "Setting up AI Image Caption project structure..." -ForegroundColor Cyan

# First, ensure we have full permissions
Write-Host "`n[1/4] Setting permissions..." -ForegroundColor Yellow
try {
    icacls . /grant "${env:USERNAME}:(OI)(CI)F" /T | Out-Null
    Write-Host "  ✓ Permissions set successfully" -ForegroundColor Green
} catch {
    Write-Host "  ⚠ Could not set permissions. Continue anyway..." -ForegroundColor Yellow
}

# Create directory structure
Write-Host "`n[2/4] Creating directories..." -ForegroundColor Yellow
$directories = @(
    "data\flickr8k",
    "src\data",
    "src\models",
    "src\train",
    "src\train\configs",
    "src\eval",
    "reports",
    "checkpoints"
)

foreach ($dir in $directories) {
    try {
        if (-not (Test-Path $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
            Write-Host "  ✓ Created: $dir" -ForegroundColor Green
        } else {
            Write-Host "  - Already exists: $dir" -ForegroundColor Gray
        }
    } catch {
        Write-Host "  ✗ Failed to create: $dir" -ForegroundColor Red
        Write-Host "    Error: $_" -ForegroundColor Red
    }
}

# Create __init__.py files
Write-Host "`n[3/4] Creating Python package files..." -ForegroundColor Yellow
$initFiles = @(
    "src\__init__.py",
    "src\data\__init__.py",
    "src\models\__init__.py",
    "src\train\__init__.py",
    "src\eval\__init__.py"
)

foreach ($file in $initFiles) {
    try {
        if (-not (Test-Path $file)) {
            New-Item -ItemType File -Path $file -Force | Out-Null
            Set-Content -Path $file -Value "# Auto-generated package file"
            Write-Host "  ✓ Created: $file" -ForegroundColor Green
        } else {
            Write-Host "  - Already exists: $file" -ForegroundColor Gray
        }
    } catch {
        Write-Host "  ✗ Failed to create: $file" -ForegroundColor Red
        Write-Host "    Error: $_" -ForegroundColor Red
    }
}

# Create .gitkeep files for empty directories
Write-Host "`n[4/4] Creating .gitkeep files..." -ForegroundColor Yellow
$gitkeepFiles = @(
    "data\flickr8k\.gitkeep",
    "checkpoints\.gitkeep"
)

foreach ($file in $gitkeepFiles) {
    try {
        if (-not (Test-Path $file)) {
            New-Item -ItemType File -Path $file -Force | Out-Null
            Write-Host "  ✓ Created: $file" -ForegroundColor Green
        }
    } catch {
        Write-Host "  ✗ Failed to create: $file" -ForegroundColor Red
    }
}

Write-Host "`n============================================================================" -ForegroundColor Cyan
Write-Host "✓ Setup complete!" -ForegroundColor Green
Write-Host "`nNext steps:" -ForegroundColor Yellow
Write-Host "  1. Run: python generate_project_files.py (to create all code files)" -ForegroundColor White
Write-Host "  2. Run: pip install -r requirements.txt (after requirements.txt is created)" -ForegroundColor White
Write-Host "  3. Download Flickr8k dataset (see data\README.md when created)" -ForegroundColor White
Write-Host "============================================================================" -ForegroundColor Cyan
